#!/usr/bin/env python3
"""Generate one VLM caption and class-aligned text semantics per FMB image.

This is an offline preprocessing step. It never runs inside the training data
loader, so caption generation is deterministic and does not slow every epoch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
CAPTION_UTILS_ROOT = REPO_ROOT / "cat_seg" / "data"
if str(CAPTION_UTILS_ROOT) not in sys.path:
    sys.path.insert(0, str(CAPTION_UTILS_ROOT))

from caption_semantics import (  # noqa: E402
    CaptionManifest,
    MANIFEST_VERSION,
    build_class_texts,
    normalize_image_key,
)


FMB_CLASSES = [
    "road",
    "sidewalk",
    "building",
    "lamp",
    "sign",
    "vegetation",
    "sky",
    "person",
    "car",
    "truck",
    "bus",
    "motocycle",
    "bicycle",
    "pole",
]

DEFAULT_PROMPT = (
    "Describe this visible-light driving scene in one concise English sentence. "
    "Mention the scene type, important visible objects, lighting, and weather when "
    "they are evident. Use concrete visual words, do not list labels, and do not "
    "speculate about objects that are not visible. Return only the caption."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--visible-root",
        required=True,
        help="FMB train/Visible directory (searched recursively)",
    )
    parser.add_argument("--output", required=True, help="Output JSON manifest")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="Hugging Face vision-language model id or local checkpoint",
    )
    parser.add_argument(
        "--classes-json",
        default="",
        help="Optional JSON list overriding the built-in 14 FMB class names",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--context-template",
        default="{class_name}. Scene context: {caption}",
        help="Must contain {class_name} and {caption}",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--max-caption-words",
        type=int,
        default=35,
        help="Bound text length before CLIP tokenization",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".png", ".jpg", ".jpeg", ".bmp"],
    )
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument(
        "--overwrite", action="store_true", help="Discard an existing manifest"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Generate only the first N images"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan inputs and print the plan without loading a VLM",
    )
    return parser.parse_args()


def load_classes(path: str) -> List[str]:
    if not path:
        return list(FMB_CLASSES)
    with open(path, "r", encoding="utf-8") as handle:
        classes = json.load(handle)
    if not isinstance(classes, list) or not all(
        isinstance(name, str) and name.strip() for name in classes
    ):
        raise ValueError("--classes-json must contain a JSON list of class names")
    return classes


def find_images(root: Path, extensions: Iterable[str]) -> List[Path]:
    allowed = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}
    return sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in allowed
    )


def clean_caption(text: str, max_words: int) -> str:
    text = " ".join(text.replace("\n", " ").strip().strip('"').split())
    for prefix in ("caption:", "description:"):
        if text.lower().startswith(prefix):
            text = text[len(prefix) :].strip()
    words = text.split()
    if max_words > 0 and len(words) > max_words:
        text = " ".join(words[:max_words]).rstrip(" ,;:") + "."
    if not text:
        raise ValueError("The VLM returned an empty caption")
    return text


class TransformersCaptioner:
    def __init__(self, model_name: str, max_new_tokens: int):
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Caption generation needs recent 'torch', 'transformers', "
                "'accelerate', and 'Pillow' packages."
            ) from exc

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(
            model_name, trust_remote_code=True
        )
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        ).eval()
        self.max_new_tokens = max_new_tokens

    def __call__(self, image: Image.Image, prompt: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[chat_text], images=[image], padding=True, return_tensors="pt"
        )
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        prompt_length = inputs["input_ids"].shape[1]
        generated = generated[:, prompt_length:]
        return self.processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0]


def atomic_write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temp_path, path)


def main() -> None:
    args = parse_args()
    if "{class_name}" not in args.context_template or "{caption}" not in args.context_template:
        raise ValueError("--context-template must contain {class_name} and {caption}")

    visible_root = Path(args.visible_root).expanduser().resolve()
    if not visible_root.is_dir():
        raise FileNotFoundError(f"Visible image directory does not exist: {visible_root}")
    output = Path(args.output).expanduser().resolve()
    classes = load_classes(args.classes_json)
    images = find_images(visible_root, args.extensions)
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise RuntimeError(f"No supported images found under {visible_root}")

    payload = {
        "version": MANIFEST_VERSION,
        "dataset": "FMB",
        "visible_root": str(visible_root),
        "caption_model": args.model,
        "prompt": args.prompt,
        "context_template": args.context_template,
        "classes": classes,
        "items": [],
    }
    if output.exists() and not args.overwrite:
        with open(output, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("classes") != classes:
            raise ValueError(
                "Existing manifest classes differ from the requested classes. "
                "Use --overwrite to start again."
            )

    completed = {
        normalize_image_key(item["image_id"])
        for item in payload.get("items", [])
        if item.get("image_id")
    }
    pending = []
    for image_path in images:
        relative = image_path.relative_to(visible_root).as_posix()
        image_id = str(Path(relative).with_suffix(""))
        if normalize_image_key(image_id) not in completed:
            pending.append((image_path, relative, image_id))

    print(
        f"Found {len(images)} images; {len(completed)} already captioned; "
        f"{len(pending)} pending."
    )
    if args.dry_run:
        return
    if not pending:
        CaptionManifest(str(output), expected_num_classes=len(classes))
        print(f"Manifest is already complete and valid: {output}")
        return

    captioner = TransformersCaptioner(args.model, args.max_new_tokens)
    for index, (image_path, relative, image_id) in enumerate(pending, start=1):
        with Image.open(image_path) as image:
            raw_caption = captioner(image.convert("RGB"), args.prompt)
        caption = clean_caption(raw_caption, args.max_caption_words)
        payload["items"].append(
            {
                "image_id": image_id,
                "file_name": relative,
                "caption": caption,
                "class_texts": build_class_texts(
                    classes, caption, args.context_template
                ),
            }
        )
        print(f"[{index}/{len(pending)}] {relative}: {caption}")
        if index % max(1, args.save_every) == 0:
            atomic_write_json(output, payload)

    payload["items"].sort(key=lambda item: normalize_image_key(item["image_id"]))
    atomic_write_json(output, payload)
    CaptionManifest(str(output), expected_num_classes=len(classes))
    print(f"Saved and validated {len(payload['items'])} captions: {output}")


if __name__ == "__main__":
    main()
