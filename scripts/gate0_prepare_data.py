"""Gate 0.2 — Prepare deterministic Test Benchmarks & Calibration Set subsets.

Supports `--max_samples 5` for dry-run verification (Rule b).
Outputs:
  - <data_dir>/manifests/<dataset>.jsonl  (normalized records + local image paths)
  - results/gate0_dataset_manifest.json   (counts, hashes, prompt strategy metadata)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import load_and_save_dataset_subset  # noqa: E402
from src.prompts import get_task_prompt_config  # noqa: E402
from src.utils import (  # noqa: E402
    ensure_hf_cache,
    load_config,
    save_json,
    save_jsonl,
    set_seed,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QA-AVIS Gate 0 dataset preparation")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "gate0_config.yaml"))
    parser.add_argument("--data_dir", type=str, default=None, help="Override paths.data_dir from config")
    parser.add_argument("--results_dir", type=str, default=None, help="Override paths.results_dir from config")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Cap samples per dataset (use --max_samples 5 for mandatory dry-run)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset of dataset names to prepare (default: all)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    ensure_hf_cache(cfg.get("paths", {}).get("hf_cache_dir"))

    data_dir = Path(args.data_dir or cfg["paths"]["data_dir"])
    results_dir = Path(args.results_dir or cfg["paths"]["results_dir"])
    manifests_dir = data_dir / "manifests"
    cache_dir = cfg.get("paths", {}).get("hf_cache_dir")

    only_set = {s.strip() for s in args.only.split(",")} if args.only else None

    manifest: Dict[str, Any] = {
        "gate": "gate0_prepare_data",
        "seed": seed,
        "data_dir": str(data_dir),
        "max_samples_override": args.max_samples,
        "prompt_strategy": cfg["prompt_strategy"]["name"],
        "benchmarks": {},
        "calibration": {},
        "totals": {"test_samples": 0, "calibration_raw_samples": 0},
    }

    # 1. Test Benchmarks (READ-ONLY)
    for name, spec in cfg["benchmarks"].items():
        if only_set and name not in only_set:
            continue
        print(f"\n[Gate 0] Preparing TEST benchmark: {name} ({spec['hf_id']}, split={spec['split']})")
        records: List[Dict[str, Any]] = load_and_save_dataset_subset(
            name=name,
            spec=spec,
            role="test",
            out_img_dir=data_dir / "images" / "test" / name,
            seed=seed,
            max_samples_override=args.max_samples,
            cache_dir=cache_dir,
        )
        out_jsonl = save_jsonl(manifests_dir / f"test_{name}.jsonl", records)
        prompt_cfg = get_task_prompt_config(name, cfg)
        manifest["benchmarks"][name] = {
            "hf_id": spec["hf_id"],
            "config": spec.get("config"),
            "split": spec["split"],
            "task_group": spec.get("task_group"),
            "count": len(records),
            "target": int(spec["max_samples"]),
            "prompt_mode": prompt_cfg["mode"],
            "max_new_tokens": prompt_cfg["max_new_tokens"],
            "manifest_jsonl": str(out_jsonl),
            "sha256": sha256_file(out_jsonl),
        }
        manifest["totals"]["test_samples"] += len(records)
        print(f"  -> Saved {len(records)} samples to {out_jsonl}")

    # 2. Calibration Set Sources (RAW — will be de-duplicated by gate0_dedup_clip.py)
    for name, spec in cfg["calibration"]["sources"].items():
        if only_set and name not in only_set:
            continue
        print(f"\n[Gate 0] Preparing CALIBRATION source: {name} ({spec['hf_id']}, split={spec['split']})")
        records = load_and_save_dataset_subset(
            name=name,
            spec=spec,
            role="calibration",
            out_img_dir=data_dir / "images" / "calibration" / name,
            seed=seed,
            max_samples_override=args.max_samples,
            cache_dir=cache_dir,
        )
        out_jsonl = save_jsonl(manifests_dir / f"cal_{name}.jsonl", records)
        prompt_cfg = get_task_prompt_config(name, cfg)
        manifest["calibration"][name] = {
            "hf_id": spec["hf_id"],
            "config": spec.get("config"),
            "split": spec["split"],
            "count": len(records),
            "target": int(spec["max_samples"]),
            "prompt_mode": prompt_cfg["mode"],
            "max_new_tokens": prompt_cfg["max_new_tokens"],
            "manifest_jsonl": str(out_jsonl),
            "sha256": sha256_file(out_jsonl),
        }
        manifest["totals"]["calibration_raw_samples"] += len(records)
        print(f"  -> Saved {len(records)} samples to {out_jsonl}")

    out_manifest = results_dir / "gate0_dataset_manifest.json"
    save_json(out_manifest, manifest)
    print(f"\n[Gate 0] Dataset manifest saved to {out_manifest}")
    print(
        f"[Gate 0] Totals — Test: {manifest['totals']['test_samples']} | "
        f"Calibration (raw): {manifest['totals']['calibration_raw_samples']}",
        flush=True,
    )
    # HF datasets streaming + pyarrow/http background threads can hang on Python exit.
    # All files and JSON manifests are already flushed and closed above.
    import os

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
