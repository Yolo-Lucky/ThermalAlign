#!/usr/bin/env python3
"""Profile CATSeg parameters, inference latency, memory, and FLOPs.

The latency measurement covers the complete ``CATSeg.forward`` call but excludes
data loading and host-to-device copies.  The default FLOP method is PyTorch
Profiler's supported-operator estimate, which works with fused CUDA kernels.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
# Prefer this repository's OpenCLIP implementation when the project has not
# been installed in editable mode.
for import_root in (REPO_ROOT, REPO_ROOT / "cat_seg" / "src"):
    path = str(import_root)
    if path not in sys.path:
        sys.path.insert(0, path)

import torch
from torch import nn

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.projects.deeplab import add_deeplab_config

from cat_seg import add_cat_seg_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure CATSeg parameters, inference latency, and GFLOPs."
    )
    parser.add_argument("--config-file", required=True, help="Detectron2 YAML config")
    parser.add_argument(
        "--weights",
        default=None,
        help="Checkpoint path. By default MODEL.WEIGHTS from the config is used.",
    )
    parser.add_argument("--height", type=int, default=448, help="Input height")
    parser.add_argument("--width", type=int, default=448, help="Input width")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20, help="Warm-up iterations")
    parser.add_argument("--iterations", type=int, default=100, help="Timed iterations")
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device, e.g. cuda, cuda:1, or cpu (default: cuda)",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "bf16"),
        default="fp32",
        help="Precision used for latency measurement (FLOPs are precision independent)",
    )
    parser.add_argument(
        "--modal-channels",
        type=int,
        default=3,
        help="Channels per auxiliary modality in the synthetic input",
    )
    parser.add_argument(
        "--disable-sliding-window",
        action="store_true",
        help="Profile a single forward crop even if sliding-window inference is enabled",
    )
    parser.add_argument(
        "--skip-flops",
        action="store_true",
        help="Only measure parameters and latency",
    )
    parser.add_argument(
        "--flops-method",
        choices=("profiler", "fvcore", "auto"),
        default="profiler",
        help=(
            "FLOP backend: profiler is robust to fused CUDA ops; fvcore uses "
            "TorchScript; auto tries fvcore then falls back to profiler"
        ),
    )
    parser.add_argument("--output-json", default="", help="Optional result JSON path")
    parser.add_argument(
        "opts",
        nargs=argparse.REMAINDER,
        help="Config overrides, e.g. MODEL.MULTIMODAL.MM_ENCODER_TYPE simple",
    )
    args = parser.parse_args()

    if args.height <= 0 or args.width <= 0 or args.batch_size <= 0:
        parser.error("height, width, and batch-size must be positive")
    if args.warmup < 0 or args.iterations <= 0:
        parser.error("warmup must be >= 0 and iterations must be positive")
    if args.modal_channels <= 0:
        parser.error("modal-channels must be positive")
    return args


def build_cfg(args: argparse.Namespace):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_cat_seg_config(cfg)
    # This research repository evolves faster than some cluster-side
    # ``add_cat_seg_config`` installations.  Preserve all fields from the YAML
    # (for example MULTIMODAL.DINO_NAME) instead of failing before the current
    # model code can consume them.  Lock the schema again after merging so
    # accidental mutations later in profiling are still rejected.
    cfg.set_new_allowed(True)
    try:
        cfg.merge_from_file(args.config_file)
        cfg.merge_from_list(args.opts)
    finally:
        cfg.set_new_allowed(False)
    cfg.defrost()
    cfg.MODEL.DEVICE = args.device
    if args.weights is not None:
        cfg.MODEL.WEIGHTS = args.weights
    if args.disable_sliding_window:
        cfg.TEST.SLIDING_WINDOW = False
    # Profiling output should not be polluted by periodic modality diagnostics.
    if hasattr(cfg.MODEL, "MULTIMODAL") and hasattr(cfg.MODEL.MULTIMODAL, "DIAG"):
        cfg.MODEL.MULTIMODAL.DIAG.ENABLED = False
    cfg.freeze()
    return cfg


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def model_storage(model: nn.Module) -> Dict[str, int]:
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    buffer_bytes = sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
    return {"parameter_bytes": parameter_bytes, "buffer_bytes": buffer_bytes}


def make_inputs(
    cfg, batch_size: int, height: int, width: int, modal_channels: int, device: torch.device
) -> List[Dict[str, Any]]:
    modality_names: Sequence[str] = tuple(cfg.MODEL.MULTIMODAL.MODALITY_VOCAB)
    samples: List[Dict[str, Any]] = []
    for _ in range(batch_size):
        # CATSeg's preprocessing expects image values in the usual [0, 255] range.
        image = torch.rand(3, height, width, device=device) * 255.0
        sample: Dict[str, Any] = {
            "image": image,
            # The current CATSeg forward reads sem_seg in eval mode as well.
            "sem_seg": torch.zeros(height, width, dtype=torch.long, device=device),
            "height": height,
            "width": width,
        }
        if modality_names:
            sample["modal_images"] = {
                name: torch.rand(modal_channels, height, width, device=device) * 255.0
                for name in modality_names
            }
        samples.append(sample)
    return samples


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32":
        return nullcontext()
    if device.type == "cpu" and precision == "fp16":
        raise ValueError("fp16 autocast is not supported on CPU; use fp32 or bf16")
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


@torch.inference_mode()
def benchmark_latency(
    model: nn.Module,
    samples: List[Dict[str, Any]],
    device: torch.device,
    precision: str,
    warmup: int,
    iterations: int,
) -> Dict[str, float]:
    with autocast_context(device, precision):
        for _ in range(warmup):
            model(samples)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
        with autocast_context(device, precision):
            for start, end in zip(starts, ends):
                start.record()
                model(samples)
                end.record()
        torch.cuda.synchronize(device)
        elapsed_ms = [start.elapsed_time(end) for start, end in zip(starts, ends)]
    else:
        elapsed_ms = []
        with autocast_context(device, precision):
            for _ in range(iterations):
                start = time.perf_counter()
                model(samples)
                elapsed_ms.append((time.perf_counter() - start) * 1000.0)

    ordered = sorted(elapsed_ms)

    def percentile(q: float) -> float:
        index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
        return ordered[index]

    mean_ms = statistics.fmean(elapsed_ms)
    return {
        "mean_ms": mean_ms,
        "median_ms": statistics.median(elapsed_ms),
        "p90_ms": percentile(0.90),
        "min_ms": min(elapsed_ms),
        "max_ms": max(elapsed_ms),
        "fps": 1000.0 * len(samples) / mean_ms,
    }


class FlopWrapper(nn.Module):
    """Expose CATSeg's list-of-dicts API as a tensor-only tracing API."""

    def __init__(self, model: nn.Module, modality_names: Sequence[str], height: int, width: int):
        super().__init__()
        self.model = model
        self.modality_names = tuple(modality_names)
        self.height = height
        self.width = width

    def forward(self, images: torch.Tensor, masks: torch.Tensor, *modalities: torch.Tensor):
        samples = []
        for batch_index in range(images.shape[0]):
            sample = {
                "image": images[batch_index],
                "sem_seg": masks[batch_index],
                "height": self.height,
                "width": self.width,
            }
            if self.modality_names:
                sample["modal_images"] = {
                    name: tensor[batch_index]
                    for name, tensor in zip(self.modality_names, modalities)
                }
            samples.append(sample)
        return self.model(samples)[0]["sem_seg"]


@contextmanager
def explicit_attention_for_flop_trace(model: nn.Module):
    """Temporarily replace fused xFormers attention with explicit attention.

    fvcore obtains FLOPs from a TorchScript graph.  The xFormers CUTLASS op has
    auxiliary integer outputs that TorchScript cannot represent, so tracing
    fails before fvcore can attach an operator handle.  CATSeg's EVA attention
    modules already provide the mathematically equivalent explicit QK^T / AV
    branch through ``xattn=False``.  This context changes only the FLOP trace;
    latency is measured before entering it with the real fused kernel.
    """

    changed_modules = []
    for module in model.modules():
        original_value = getattr(module, "xattn", None)
        if original_value is not None and bool(original_value):
            changed_modules.append((module, original_value))
            module.xattn = False
    try:
        yield len(changed_modules)
    finally:
        for module, original_value in changed_modules:
            module.xattn = original_value


@torch.inference_mode()
def measure_flops(
    model: nn.Module, samples: List[Dict[str, Any]], cfg
) -> Tuple[float, Dict[str, int], List[str], int]:
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError as error:
        raise RuntimeError("fvcore is required for FLOP analysis") from error

    modality_names: Sequence[str] = tuple(cfg.MODEL.MULTIMODAL.MODALITY_VOCAB)
    height, width = samples[0]["image"].shape[-2:]
    wrapper = FlopWrapper(model, modality_names, height, width)
    images = torch.stack([sample["image"] for sample in samples])
    masks = torch.stack([sample["sem_seg"] for sample in samples])
    modal_batches = tuple(
        torch.stack([sample["modal_images"][name] for sample in samples])
        for name in modality_names
    )
    with explicit_attention_for_flop_trace(model) as replaced_attention_modules:
        analysis = FlopCountAnalysis(wrapper, (images, masks, *modal_batches))
        analysis.tracer_warnings("none")
        total = analysis.total()
        unsupported = {
            str(name): int(count) for name, count in analysis.unsupported_ops().items()
        }
        uncalled = sorted(analysis.uncalled_modules())
    return total, unsupported, uncalled, replaced_attention_modules


@torch.inference_mode()
def measure_flops_with_profiler(
    model: nn.Module,
    samples: List[Dict[str, Any]],
    device: torch.device,
) -> Tuple[float, int]:
    """Estimate supported operator FLOPs without TorchScript tracing.

    PyTorch Profiler currently supplies formulas for matrix multiplications and
    2-D convolutions.  Other operators are executed but may contribute zero to
    this estimate.  This is the same practical reporting style used by many
    benchmark scripts and remains usable when a fused CUDA op is not traceable.
    """

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with explicit_attention_for_flop_trace(model) as replaced_attention_modules:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        with torch.profiler.profile(
            activities=activities,
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_flops=True,
        ) as profile:
            model(samples)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    total_flops = float(
        sum((getattr(event, "flops", 0) or 0) for event in profile.key_averages())
    )
    if total_flops <= 0:
        raise RuntimeError("PyTorch Profiler returned zero FLOPs for all supported operators")
    return total_flops, replaced_attention_modules


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    if device.type == "cuda":
        # CATSeg constructs its auxiliary backbone directly on ``cuda``.  Set
        # the active device first so ``--device cuda:N`` is respected there.
        # Older PyTorch releases reject torch.device("cuda") because it has no
        # explicit index, even when Slurm exposes exactly one GPU.
        device_index = device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        torch.cuda.set_device(device_index)
        device = torch.device("cuda", device_index)
        args.device = str(device)

    cfg = build_cfg(args)
    print(f"Building model from {args.config_file} ...")
    model = build_model(cfg)
    weights = str(cfg.MODEL.WEIGHTS or "")
    if weights:
        print(f"Loading checkpoint: {weights}")
        DetectionCheckpointer(model).load(weights)
    else:
        print("No checkpoint supplied; architecture metrics remain valid with initialized weights.")
    model.to(device).eval()

    samples = make_inputs(
        cfg, args.batch_size, args.height, args.width, args.modal_channels, device
    )
    parameters = count_parameters(model)
    storage = model_storage(model)
    latency = benchmark_latency(
        model, samples, device, args.precision, args.warmup, args.iterations
    )

    result: Dict[str, Any] = {
        "config_file": os.path.abspath(args.config_file),
        "weights": weights,
        "device": str(device),
        "precision": args.precision,
        "input_shape": [args.batch_size, 3, args.height, args.width],
        "sliding_window": bool(cfg.TEST.SLIDING_WINDOW),
        "parameters": parameters,
        "storage": storage,
        "warmup_iterations": args.warmup,
        "measured_iterations": args.iterations,
        "latency": latency,
    }

    print("\n========== CATSeg Benchmark ==========")
    print(f"Config:               {os.path.abspath(args.config_file)}")
    print(f"Checkpoint:           {weights or 'not loaded'}")
    print(f"Device:               {device}")
    print(f"Precision:            {args.precision}")
    print(f"Input:                {args.batch_size} x 3 x {args.height} x {args.width}")
    print(f"Sliding window:       {bool(cfg.TEST.SLIDING_WINDOW)}")
    print(
        f"Total parameters:     {parameters['total']:,} "
        f"({parameters['total'] / 1e6:.2f} M)"
    )
    print(
        f"Trainable parameters: {parameters['trainable']:,} "
        f"({parameters['trainable'] / 1e6:.2f} M)"
    )
    print(
        f"Frozen parameters:    {parameters['frozen']:,} "
        f"({parameters['frozen'] / 1e6:.2f} M)"
    )
    print(f"Parameter memory:     {storage['parameter_bytes'] / 1024 ** 2:.2f} MiB")
    print(f"Buffer memory:        {storage['buffer_bytes'] / 1024 ** 2:.2f} MiB")
    print(f"Warm-up iterations:   {args.warmup}")
    print(f"Measured iterations:  {args.iterations}")
    print(f"Mean latency:         {latency['mean_ms']:.2f} ms/batch")
    print(f"Median (P50):         {latency['median_ms']:.2f} ms/batch")
    print(f"P90 latency:          {latency['p90_ms']:.2f} ms/batch")
    print(
        f"Min / max latency:    {latency['min_ms']:.2f} / "
        f"{latency['max_ms']:.2f} ms/batch"
    )
    print(f"Throughput:           {latency['fps']:.2f} images/s")

    if not args.skip_flops:
        fvcore_error = None
        try:
            if args.flops_method == "profiler":
                total_flops, replaced_attention_modules = measure_flops_with_profiler(
                    model, samples, device
                )
                unsupported: Dict[str, int] = {}
                uncalled: List[str] = []
                flops_method = "PyTorch Profiler supported-operator estimate"
                convention = (
                    "PyTorch Profiler operator formulas; multiply and add may be "
                    "counted as separate floating-point operations"
                )
            else:
                try:
                    total_flops, unsupported, uncalled, replaced_attention_modules = (
                        measure_flops(model, samples, cfg)
                    )
                    flops_method = "fvcore TorchScript operator estimate"
                    convention = "fvcore: one fused multiply-add counts as one operation"
                except Exception as error:
                    if args.flops_method == "fvcore":
                        raise
                    fvcore_error = f"{type(error).__name__}: {error}"
                    total_flops, replaced_attention_modules = measure_flops_with_profiler(
                        model, samples, device
                    )
                    unsupported = {}
                    uncalled = []
                    flops_method = (
                        "PyTorch Profiler supported-operator estimate "
                        "(automatic fallback from fvcore)"
                    )
                    convention = (
                        "PyTorch Profiler operator formulas; multiply and add may be "
                        "counted as separate floating-point operations"
                    )

            result["flops"] = {
                "total": total_flops,
                "gflops": total_flops / 1e9,
                "gflops_per_image": total_flops / args.batch_size / 1e9,
                "unsupported_ops": unsupported,
                "uncalled_modules": uncalled,
                "method": flops_method,
                "convention": convention,
                "attention_trace_backend": "explicit_qk_softmax_av",
                "xformers_modules_replaced_for_trace": replaced_attention_modules,
            }
            if fvcore_error is not None:
                result["flops"]["fvcore_error"] = fvcore_error
            print(f"GFLOPs per batch:     {total_flops / 1e9:.2f}")
            print(f"GFLOPs per image:     {total_flops / args.batch_size / 1e9:.2f}")
            print(f"FLOPs method:         {flops_method}")
            if replaced_attention_modules:
                print(
                    "FLOP attention:        explicit QK^T/AV trace "
                    f"({replaced_attention_modules} fused xFormers modules)"
                )
            if unsupported:
                print(f"Unsupported ops:      {unsupported}")
                print("WARNING: GFLOPs are a lower bound because unsupported ops were not counted.")
            if uncalled:
                print(f"Uncalled modules:     {len(uncalled)} (saved in JSON when requested)")
            if fvcore_error is not None:
                print(f"fvcore fallback:      {fvcore_error}")
        except Exception as error:  # latency and parameter results are still useful
            result["flops_error"] = f"{type(error).__name__}: {error}"
            print(f"GFLOPs:               unavailable ({type(error).__name__}: {error})")

    print("=======================================")

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Result JSON       : {output_path.resolve()}")


if __name__ == "__main__":
    main()
