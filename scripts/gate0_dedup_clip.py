"""Gate 0.3 — CLIP De-duplication between Calibration Set and ALL Test Benchmarks.

Implements Non-Negotiable Rule 1 (Zero Data Leakage):
  Compute L2-normalized CLIP image embeddings (openai/clip-vit-base-patch32) for
  all calibration and test images; drop any calibration sample whose maximum cosine
  similarity to any test image exceeds threshold (0.95).

Supports `--max_samples 5` for dry-run verification (Rule b).
Outputs:
  - results/gate0_dedup_report.json
  - results/gate0_calibration_clean.json
  - <data_dir>/manifests/calibration_clean.jsonl
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (  # noqa: E402
    cleanup_cuda,
    ensure_hf_cache,
    get_vram_stats_gb,
    load_config,
    load_json,
    load_jsonl,
    save_json,
    save_jsonl,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QA-AVIS Gate 0 CLIP de-duplication")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "gate0_config.yaml"))
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--results_dir", type=str, default=None)
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Cap samples per dataset manifest (use --max_samples 5 for mandatory dry-run)",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override CLIP cosine threshold")
    return parser.parse_args()


def encode_images(
    image_paths: List[str],
    model,
    processor,
    device: str,
    batch_size: int = 64,
    desc: str = "Encoding images",
) -> np.ndarray:
    """Compute L2-normalized CLIP image embeddings with NaN/Inf checks."""
    import torch

    feats: List[np.ndarray] = []
    for start in tqdm(range(0, len(image_paths), batch_size), desc=desc):
        batch_paths = image_paths[start : start + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = processor(images=imgs, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            emb = model.get_image_features(**inputs)
            if not isinstance(emb, torch.Tensor):
                # Compatibility if a transformers version returns BaseModelOutput
                emb = emb.pooler_output
            if not torch.isfinite(emb).all():
                raise FloatingPointError(f"Non-finite CLIP embeddings detected in batch starting at {start}!")
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        feats.append(emb.detach().cpu().float().numpy())
        del inputs, emb, imgs

    cleanup_cuda()
    if not feats:
        return np.zeros((0, 512), dtype=np.float32)
    return np.concatenate(feats, axis=0)


def main() -> None:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    ensure_hf_cache(cfg.get("paths", {}).get("hf_cache_dir"))

    data_dir = Path(args.data_dir or cfg["paths"]["data_dir"])
    results_dir = Path(args.results_dir or cfg["paths"]["results_dir"])
    manifest_path = results_dir / "gate0_dataset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest_path}. Run scripts/gate0_prepare_data.py first."
        )
    manifest = load_json(manifest_path)

    clip_model_id = cfg["dedup"]["clip_model"]
    threshold = float(args.threshold if args.threshold is not None else cfg["dedup"]["cosine_threshold"])
    batch_size = int(cfg["dedup"].get("batch_size", 64))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load all test and calibration records
    test_records: List[Dict[str, Any]] = []
    for ds_name, info in manifest["benchmarks"].items():
        rows = load_jsonl(info["manifest_jsonl"])
        if args.max_samples is not None:
            rows = rows[: int(args.max_samples)]
        test_records.extend(rows)

    cal_records: List[Dict[str, Any]] = []
    for ds_name, info in manifest["calibration"].items():
        rows = load_jsonl(info["manifest_jsonl"])
        if args.max_samples is not None:
            rows = rows[: int(args.max_samples)]
        cal_records.extend(rows)

    if not test_records or not cal_records:
        raise RuntimeError(
            f"Insufficient records for de-duplication: test={len(test_records)}, cal={len(cal_records)}"
        )

    print(
        f"[Gate 0 Dedup] Loading {clip_model_id} on {device} | "
        f"test={len(test_records)}, cal={len(cal_records)}, threshold={threshold}"
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    processor = CLIPProcessor.from_pretrained(clip_model_id)
    model = CLIPModel.from_pretrained(clip_model_id).to(device)
    model.eval()

    # Deduplicate image paths before encoding for speed
    unique_test_paths = sorted({r["image_path"] for r in test_records})
    unique_cal_paths = sorted({r["image_path"] for r in cal_records})

    test_emb = encode_images(unique_test_paths, model, processor, device, batch_size=batch_size, desc="CLIP test")
    cal_emb = encode_images(unique_cal_paths, model, processor, device, batch_size=batch_size, desc="CLIP cal")

    # Cosine similarity matrix: (N_cal_unique, N_test_unique)
    sim_matrix = cal_emb @ test_emb.T
    if not np.isfinite(sim_matrix).all():
        raise FloatingPointError("Non-finite values found in CLIP cosine similarity matrix!")

    test_path_to_ds: Dict[str, str] = {}
    for r in test_records:
        test_path_to_ds.setdefault(r["image_path"], r["dataset"])

    cal_path_stats: Dict[str, Dict[str, Any]] = {}
    max_sim_per_cal = sim_matrix.max(axis=1)
    argmax_per_cal = sim_matrix.argmax(axis=1)
    for i, cpath in enumerate(unique_cal_paths):
        msim = float(max_sim_per_cal[i])
        tpath = unique_test_paths[int(argmax_per_cal[i])]
        cal_path_stats[cpath] = {
            "max_sim": msim,
            "closest_test_dataset": test_path_to_ds[tpath],
            "closest_test_path": tpath,
            "is_duplicate": msim > threshold,
        }

    kept_records: List[Dict[str, Any]] = []
    removed_records: List[Dict[str, Any]] = []
    removed_by_source: Dict[str, int] = {}
    kept_by_source: Dict[str, int] = {}

    for r in cal_records:
        st = cal_path_stats[r["image_path"]]
        src = r["dataset"]
        if st["is_duplicate"]:
            removed_by_source[src] = removed_by_source.get(src, 0) + 1
            removed_records.append(
                {
                    "id": r["id"],
                    "dataset": src,
                    "max_sim": round(st["max_sim"], 6),
                    "closest_test_dataset": st["closest_test_dataset"],
                }
            )
        else:
            kept_by_source[src] = kept_by_source.get(src, 0) + 1
            kept_records.append(r)

    max_sim_before = float(max_sim_per_cal.max())
    kept_sims = [cal_path_stats[r["image_path"]]["max_sim"] for r in kept_records]
    max_sim_after = float(max(kept_sims)) if kept_sims else None

    elapsed = round(time.perf_counter() - t0, 3)
    vram_stats = get_vram_stats_gb()

    clean_jsonl = save_jsonl(data_dir / "manifests" / "calibration_clean.jsonl", kept_records)
    clean_ids_payload = {
        "clip_model": clip_model_id,
        "threshold": threshold,
        "count": len(kept_records),
        "clean_jsonl": str(clean_jsonl),
        "kept_by_source": kept_by_source,
        "sample_keys": [f"{r['dataset']}::{r['id']}" for r in kept_records],
    }
    save_json(results_dir / "gate0_calibration_clean.json", clean_ids_payload)

    report = {
        "gate": "gate0_dedup_clip",
        "clip_model": clip_model_id,
        "cosine_threshold": threshold,
        "device": device,
        "max_samples_override": args.max_samples,
        "test_samples": len(test_records),
        "unique_test_images": len(unique_test_paths),
        "calibration_raw_samples": len(cal_records),
        "unique_calibration_images": len(unique_cal_paths),
        "removed_samples": len(removed_records),
        "kept_samples": len(kept_records),
        "removed_by_source": removed_by_source,
        "kept_by_source": kept_by_source,
        "max_similarity_before_dedup": round(max_sim_before, 6),
        "max_similarity_after_dedup": round(max_sim_after, 6) if max_sim_after is not None else None,
        "elapsed_sec": elapsed,
        "peak_vram_gb": vram_stats,
        "removed_examples": removed_records[:20],
        "clean_manifest_jsonl": str(clean_jsonl),
    }
    report_path = results_dir / "gate0_dedup_report.json"
    save_json(report_path, report)

    print(
        f"[Gate 0 Dedup] Done in {elapsed:.2f}s | "
        f"removed={len(removed_records)} / {len(cal_records)} | "
        f"kept={len(kept_records)} | "
        f"max_sim_before={max_sim_before:.4f} | "
        f"max_sim_after={max_sim_after if max_sim_after is not None else 'N/A'}"
    )
    print(f"[Gate 0 Dedup] Saved report to {report_path}")


if __name__ == "__main__":
    main()
