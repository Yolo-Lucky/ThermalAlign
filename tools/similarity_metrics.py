"""Metrics for comparing paired image-text similarity matrices.

The functions in this module intentionally operate on *unscaled cosine
similarities*.  In particular, a model's learned ``logit_scale`` must not be
applied before calling them, otherwise scores from different models are not
directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np


@dataclass
class SimilarityEvaluation:
    """Aggregate metrics and paired per-query observations."""

    metrics: Dict[str, float]
    per_query: Dict[str, np.ndarray]


def _validate_inputs(
    similarity: np.ndarray,
    text_to_image: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    similarity = np.asarray(similarity)
    text_to_image = np.asarray(text_to_image, dtype=np.int64)

    if similarity.ndim != 2:
        raise ValueError(
            f"similarity must be a 2-D [images, texts] matrix, got "
            f"shape={similarity.shape}"
        )
    n_images, n_texts = similarity.shape
    if n_images < 2 or n_texts < 2:
        raise ValueError("at least two images and two texts are required")
    if text_to_image.shape != (n_texts,):
        raise ValueError(
            "text_to_image must contain one image index per text: "
            f"expected {(n_texts,)}, got {text_to_image.shape}"
        )
    if np.any(text_to_image < 0) or np.any(text_to_image >= n_images):
        raise ValueError("text_to_image contains an out-of-range image index")
    counts = np.bincount(text_to_image, minlength=n_images)
    if np.any(counts == 0):
        missing = np.flatnonzero(counts == 0).tolist()
        raise ValueError(f"images without a positive text: {missing[:20]}")
    if not np.isfinite(similarity).all():
        raise ValueError("similarity contains NaN or infinity")
    return similarity, text_to_image


def evaluate_paired_similarity(
    similarity: np.ndarray,
    text_to_image: np.ndarray,
    ks: Iterable[int] = (1, 5, 10),
) -> SimilarityEvaluation:
    """Evaluate image-to-text and text-to-image alignment.

    ``text_to_image[j]`` is the index of the image paired with text ``j``.
    Multiple texts may map to the same image.  Ranks use the best positive and
    count strictly higher negative scores; exact floating-point ties are thus
    handled optimistically and deterministically.
    """

    similarity, text_to_image = _validate_inputs(similarity, text_to_image)
    n_images, n_texts = similarity.shape
    ks = tuple(sorted({int(k) for k in ks if int(k) > 0}))
    if not ks:
        raise ValueError("ks must contain at least one positive integer")

    text_indices = np.arange(n_texts, dtype=np.int64)
    positive_similarity = np.asarray(
        similarity[text_to_image, text_indices], dtype=np.float64
    )

    # Statistics over all non-matching cells without materializing an N x M
    # boolean mask (important for COCO-style 5k x 25k retrieval evaluation).
    total_sum = 0.0
    total_sq_sum = 0.0
    # Keep peak memory bounded when ``similarity`` is a large on-disk memmap.
    for start in range(0, n_images, 256):
        block = np.asarray(similarity[start : start + 256], dtype=np.float64)
        total_sum += float(block.sum(dtype=np.float64))
        total_sq_sum += float(np.einsum("ij,ij->", block, block))
    positive_sum = float(positive_similarity.sum())
    positive_sq_sum = float(np.square(positive_similarity).sum())
    negative_count = n_images * n_texts - n_texts
    negative_sum = total_sum - positive_sum
    negative_sq_sum = total_sq_sum - positive_sq_sum
    negative_mean = negative_sum / negative_count
    negative_var = max(
        negative_sq_sum / negative_count - negative_mean * negative_mean,
        0.0,
    )

    i2t_best_positive = np.empty(n_images, dtype=np.float64)
    i2t_hardest_negative = np.empty(n_images, dtype=np.float64)
    i2t_rank = np.empty(n_images, dtype=np.int64)

    for image_idx in range(n_images):
        row = np.asarray(similarity[image_idx], dtype=np.float64)
        positive_columns = np.flatnonzero(text_to_image == image_idx)
        best_positive = float(row[positive_columns].max())
        negative_row = row[text_to_image != image_idx]
        hardest_negative = float(negative_row.max())
        i2t_best_positive[image_idx] = best_positive
        i2t_hardest_negative[image_idx] = hardest_negative
        i2t_rank[image_idx] = 1 + int(np.count_nonzero(negative_row > best_positive))

    t2i_hardest_negative = np.empty(n_texts, dtype=np.float64)
    t2i_rank = np.empty(n_texts, dtype=np.int64)
    for text_idx, positive_image_idx in enumerate(text_to_image):
        column = np.asarray(similarity[:, text_idx], dtype=np.float64)
        positive = float(column[positive_image_idx])
        if positive_image_idx == 0:
            negative_column = column[1:]
        elif positive_image_idx == n_images - 1:
            negative_column = column[:-1]
        else:
            negative_column = np.concatenate(
                [column[:positive_image_idx], column[positive_image_idx + 1 :]]
            )
        hardest_negative = float(negative_column.max())
        t2i_hardest_negative[text_idx] = hardest_negative
        t2i_rank[text_idx] = 1 + int(np.count_nonzero(negative_column > positive))

    i2t_hard_margin = i2t_best_positive - i2t_hardest_negative
    t2i_hard_margin = positive_similarity - t2i_hardest_negative

    metrics: Dict[str, float] = {
        "num_images": float(n_images),
        "num_texts": float(n_texts),
        "positive_similarity_mean": float(positive_similarity.mean()),
        "positive_similarity_std": float(positive_similarity.std(ddof=0)),
        "negative_similarity_mean": float(negative_mean),
        "negative_similarity_std": float(np.sqrt(negative_var)),
        "similarity_margin": float(positive_similarity.mean() - negative_mean),
        "i2t_hard_margin_mean": float(i2t_hard_margin.mean()),
        "t2i_hard_margin_mean": float(t2i_hard_margin.mean()),
        "i2t_mean_rank": float(i2t_rank.mean()),
        "i2t_median_rank": float(np.median(i2t_rank)),
        "t2i_mean_rank": float(t2i_rank.mean()),
        "t2i_median_rank": float(np.median(t2i_rank)),
    }

    per_query: Dict[str, np.ndarray] = {
        "positive_similarity": positive_similarity,
        "i2t_best_positive": i2t_best_positive,
        "i2t_hardest_negative": i2t_hardest_negative,
        "i2t_hard_margin": i2t_hard_margin,
        "i2t_rank": i2t_rank,
        "t2i_hardest_negative": t2i_hardest_negative,
        "t2i_hard_margin": t2i_hard_margin,
        "t2i_rank": t2i_rank,
    }

    for k in ks:
        i2t_hit = (i2t_rank <= min(k, n_texts)).astype(np.float64)
        t2i_hit = (t2i_rank <= min(k, n_images)).astype(np.float64)
        metrics[f"i2t_recall_at_{k}"] = float(i2t_hit.mean() * 100.0)
        metrics[f"t2i_recall_at_{k}"] = float(t2i_hit.mean() * 100.0)
        per_query[f"i2t_recall_at_{k}"] = i2t_hit * 100.0
        per_query[f"t2i_recall_at_{k}"] = t2i_hit * 100.0

    return SimilarityEvaluation(metrics=metrics, per_query=per_query)


def paired_bootstrap_difference(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 2026,
) -> Dict[str, float]:
    """Paired bootstrap CI for ``mean(values_a - values_b)``."""

    values_a = np.asarray(values_a, dtype=np.float64)
    values_b = np.asarray(values_b, dtype=np.float64)
    if values_a.shape != values_b.shape:
        raise ValueError(
            f"paired arrays must have the same shape: {values_a.shape} vs "
            f"{values_b.shape}"
        )
    if values_a.ndim != 1 or values_a.size == 0:
        raise ValueError("paired arrays must be non-empty and one-dimensional")
    if samples <= 0:
        raise ValueError("samples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    difference = values_a - values_b
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(samples, dtype=np.float64)

    # Chunk the resampling to avoid allocating samples x observations for a
    # large retrieval set.
    # Keep the temporary integer index array around 16 MiB or smaller.
    max_indices_per_chunk = 2_000_000
    chunk = max(
        1,
        min(samples, 256, max_indices_per_chunk // difference.size),
    )
    for start in range(0, samples, chunk):
        stop = min(start + chunk, samples)
        indices = rng.integers(
            0,
            difference.size,
            size=(stop - start, difference.size),
        )
        bootstrap_means[start:stop] = difference[indices].mean(axis=1)

    alpha = (1.0 - confidence) / 2.0
    ci_low, ci_high = np.quantile(bootstrap_means, [alpha, 1.0 - alpha])
    probability_non_positive = float(np.mean(bootstrap_means <= 0.0))
    probability_non_negative = float(np.mean(bootstrap_means >= 0.0))
    p_two_sided = min(
        1.0,
        2.0 * min(probability_non_positive, probability_non_negative),
    )
    return {
        "delta_mean": float(difference.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_two_sided": float(p_two_sided),
    }
