"""Dataset loaders and schema normalizers for QA-AVIS Gate 0.

Normalizes every benchmark (read-only test) and calibration source into a unified
JSONL schema with images saved locally in `data_dir` for deterministic reuse across
Gate 0 -> Gate 4 (Rule 1: Zero Data Leakage, Rule 2: Apples-to-Apples).
"""

from __future__ import annotations

import base64
import io
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from tqdm import tqdm


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _decode_image(
    raw_img: Any,
    hf_id: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Image.Image:
    """Convert PIL Image, HF image dict, base64 string, or repo-relative path to RGB PIL Image."""
    if isinstance(raw_img, Image.Image):
        return raw_img.convert("RGB")
    if isinstance(raw_img, dict):
        if raw_img.get("bytes") is not None:
            return Image.open(io.BytesIO(raw_img["bytes"])).convert("RGB")
        if raw_img.get("path"):
            p = Path(raw_img["path"])
            if p.exists():
                return Image.open(p).convert("RGB")
            if hf_id:
                from huggingface_hub import hf_hub_download

                local_path = hf_hub_download(
                    repo_id=hf_id,
                    filename=str(raw_img["path"]),
                    repo_type="dataset",
                    cache_dir=cache_dir,
                )
                return Image.open(local_path).convert("RGB")
    if isinstance(raw_img, (bytes, bytearray)):
        return Image.open(io.BytesIO(raw_img)).convert("RGB")
    if isinstance(raw_img, str):
        # Only treat short strings as local paths or HF repo-relative filenames;
        # base64-encoded images (e.g., HR-Bench) exceed OS path limits and raise ENAMETOOLONG.
        if len(raw_img) < 512 and "\n" not in raw_img and not raw_img.startswith("data:image"):
            p = Path(raw_img)
            if p.exists():
                return Image.open(p).convert("RGB")
            if hf_id and ("/" in raw_img or raw_img.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))):
                from huggingface_hub import hf_hub_download

                local_path = hf_hub_download(
                    repo_id=hf_id,
                    filename=raw_img,
                    repo_type="dataset",
                    cache_dir=cache_dir,
                )
                return Image.open(local_path).convert("RGB")
        # Otherwise decode base64 string (common in HR-Bench parquet exports)
        b64 = raw_img.split(",", 1)[1] if raw_img.startswith("data:image") else raw_img
        img_bytes = base64.b64decode(b64)
        return Image.open(io.BytesIO(img_bytes)).convert("RGB")

    raise ValueError(f"Unsupported image object type: {type(raw_img).__name__}")


def _save_image(img: Image.Image, out_path: Path, lossless: bool = False) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if lossless:
        img.save(out_path, format="PNG")
    else:
        img.save(out_path, format="JPEG", quality=95)
    return out_path


def _extract_row_fields(name: str, row: Dict[str, Any], idx: int) -> Tuple[str, str, Optional[List[str]], str, Dict[str, Any], Any]:
    """Extract (sample_id, question, options, answer, meta, raw_image) for supported datasets."""
    meta: Dict[str, Any] = {}

    if name == "vstar_bench":
        sample_id = str(row.get("question_id", row.get("id", f"vstar_{idx}")))
        question = str(row.get("text", row.get("question", "")))
        options = row.get("options") or row.get("choices")
        answer = str(row.get("label", row.get("answer", "")))
        meta["category"] = row.get("category")
        return sample_id, question, options, answer, meta, row.get("image")

    if name == "hrbench_4k":
        sample_id = str(row.get("index", row.get("id", f"hrbench_{idx}")))
        question = str(row.get("question", ""))
        options = []
        for k in ["A", "B", "C", "D"]:
            if k in row and row[k] is not None:
                options.append(str(row[k]))
        if not options:
            options = row.get("options") or row.get("choices") or None
        answer = str(row.get("answer", ""))
        meta["category"] = row.get("category")
        meta["cycle_category"] = row.get("cycle_category")
        return sample_id, question, options, answer, meta, row.get("image")

    if name == "pope":
        sample_id = str(row.get("id", row.get("question_id", f"pope_{idx}")))
        question = str(row.get("question", ""))
        answer = str(row.get("answer", "")).strip()
        meta["category"] = row.get("category")
        meta["image_source"] = row.get("image_source")
        return sample_id, question, None, answer, meta, row.get("image")

    if name in ("gqa", "gqa_cal"):
        sample_id = str(row.get("id", row.get("question_id", f"{name}_{idx}")))
        if "question" in row and row["question"] is not None:
            question = str(row["question"])
            answer = str(row.get("answer", row.get("fullAnswer", "")))
        elif "conversations" in row and isinstance(row["conversations"], list):
            convs = row["conversations"]
            question = str(convs[0].get("value", "")).replace("<image>", "").strip()
            answer = str(convs[1].get("value", "")).strip() if len(convs) > 1 else ""
        else:
            question = str(row.get("text", ""))
            answer = str(row.get("label", ""))
        meta["image_id"] = row.get("imageId", row.get("image_id"))
        return sample_id, question, None, answer, meta, row.get("image")

    if name == "mathvista":
        sample_id = str(row.get("pid", row.get("id", f"mathvista_{idx}")))
        question = str(row.get("question", ""))
        choices = row.get("choices")
        options = [str(c) for c in choices] if choices else None
        answer = str(row.get("answer", ""))
        meta["question_type"] = row.get("question_type")
        meta["answer_type"] = row.get("answer_type")
        meta["metadata"] = row.get("metadata")
        raw_img = row.get("decoded_image") if row.get("decoded_image") is not None else row.get("image")
        return sample_id, question, options, answer, meta, raw_img

    if name == "textvqa":
        sample_id = str(row.get("question_id", row.get("id", f"textvqa_{idx}")))
        question = str(row.get("question", ""))
        answers = row.get("answers")
        if isinstance(answers, list) and answers:
            answer = str(max(set(answers), key=answers.count))
            meta["all_answers"] = [str(a) for a in answers]
        else:
            answer = str(row.get("answer", ""))
        return sample_id, question, None, answer, meta, row.get("image")

    if name == "chartqa":
        sample_id = str(row.get("id", f"chartqa_{idx}"))
        question = str(row.get("query", row.get("question", "")))
        label = row.get("label", row.get("answer", ""))
        if isinstance(label, list) and label:
            answer = str(label[0])
            meta["all_answers"] = [str(x) for x in label]
        else:
            answer = str(label)
        meta["type"] = row.get("type")
        return sample_id, question, None, answer, meta, row.get("image")

    if name == "aokvqa":
        sample_id = str(row.get("question_id", row.get("id", f"aokvqa_{idx}")))
        question = str(row.get("question", ""))
        choices = row.get("choices")
        options = [str(c) for c in choices] if choices else None
        ans_idx = row.get("correct_choice_idx")
        if options is not None and ans_idx is not None and 0 <= int(ans_idx) < len(options):
            answer = LETTERS[int(ans_idx)] if int(ans_idx) < len(LETTERS) else str(options[int(ans_idx)])
        else:
            direct = row.get("direct_answers")
            answer = str(direct[0]) if isinstance(direct, list) and direct else str(row.get("answer", ""))
        meta["difficult_direct_answer"] = row.get("difficult_direct_answer")
        return sample_id, question, options, answer, meta, row.get("image")

    if name == "scienceqa":
        sample_id = str(row.get("id", f"scienceqa_{idx}"))
        hint = str(row.get("hint", "") or "").strip()
        q = str(row.get("question", "")).strip()
        question = f"{hint}\n{q}" if hint else q
        choices = row.get("choices")
        options = [str(c) for c in choices] if choices else None
        ans_idx = row.get("answer")
        if options is not None and isinstance(ans_idx, int) and 0 <= ans_idx < len(options):
            answer = LETTERS[ans_idx] if ans_idx < len(LETTERS) else str(options[ans_idx])
        else:
            answer = str(ans_idx)
        meta["subject"] = row.get("subject")
        meta["topic"] = row.get("topic")
        return sample_id, question, options, answer, meta, row.get("image")

    raise ValueError(f"Unknown dataset name: {name}")


def _load_gqa_paired_streaming(
    hf_id: str,
    inst_config: str,
    images_config: str,
    split: str,
    target_n: int,
    seed: int,
    role: str,
    name: str,
    out_img_dir: Path,
    lossless: bool,
    cache_dir: Optional[str],
) -> List[Dict[str, Any]]:
    """Load paired GQA instructions + images configs via streaming without downloading 30GB."""
    from datasets import load_dataset

    inst_ds = load_dataset(hf_id, inst_config, split=split, streaming=True, cache_dir=cache_dir)
    rng = random.Random(seed)
    pool_target = max(target_n * 3, target_n + 50)
    reservoir: List[Dict[str, Any]] = []
    for row in inst_ds:
        reservoir.append(row)
        if len(reservoir) >= pool_target:
            break
    if len(reservoir) > target_n:
        rng.shuffle(reservoir)
        selected_inst = reservoir[:target_n]
    else:
        selected_inst = reservoir

    needed_img_ids = {str(r.get("imageId", r.get("image_id"))) for r in selected_inst}
    needed_img_ids.discard("None")
    if not needed_img_ids:
        raise RuntimeError(f"No imageId found in {hf_id} ({inst_config}/{split}).")

    img_ds = load_dataset(hf_id, images_config, split=split, streaming=True, cache_dir=cache_dir)
    found_imgs: Dict[str, Image.Image] = {}
    max_scan = max(20000, len(needed_img_ids) * 40)
    for scanned, row in enumerate(img_ds, start=1):
        img_id = str(row.get("id", row.get("imageId", row.get("image_id"))))
        if img_id in needed_img_ids and row.get("image") is not None:
            found_imgs[img_id] = _decode_image(row["image"], hf_id=hf_id, cache_dir=cache_dir)
            if len(found_imgs) == len(needed_img_ids):
                break
        if scanned >= max_scan and len(found_imgs) >= min(target_n, len(needed_img_ids)):
            break

    ext = "png" if lossless else "jpg"
    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(tqdm(selected_inst, desc=f"Saving {name}")):
        img_id = str(row.get("imageId", row.get("image_id")))
        if img_id not in found_imgs:
            continue
        sample_id, question, options, answer, meta, _ = _extract_row_fields(name, row, idx)
        img_path = _save_image(found_imgs[img_id], out_img_dir / f"{len(records):05d}_{img_id}.{ext}", lossless=lossless)
        records.append(
            {
                "id": sample_id,
                "dataset": name,
                "role": role,
                "split": split,
                "image_path": str(img_path),
                "question": question,
                "options": options,
                "answer": answer,
                "meta": meta,
            }
        )
    if len(records) == 0:
        raise RuntimeError(
            f"Paired GQA streaming yielded 0 matched images for {hf_id} "
            f"({inst_config}/{images_config}, split={split})."
        )
    return records


def load_and_save_dataset_subset(
    name: str,
    spec: Dict[str, Any],
    role: str,
    out_img_dir: Path,
    seed: int = 42,
    max_samples_override: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Download/stream a deterministic subset of a dataset and save images locally."""
    from datasets import load_dataset

    hf_id = spec["hf_id"]
    hf_config = spec.get("config")
    images_config = spec.get("images_config")
    split = spec["split"]
    streaming = bool(spec.get("streaming", True))
    require_image = bool(spec.get("require_image", False))
    target_n = int(spec["max_samples"])
    if max_samples_override is not None:
        target_n = min(target_n, int(max_samples_override))

    lossless = spec.get("task_group") == "fine_grained" or name in ("vstar_bench", "hrbench_4k")
    ext = "png" if lossless else "jpg"

    if images_config:
        return _load_gqa_paired_streaming(
            hf_id=hf_id,
            inst_config=hf_config,
            images_config=images_config,
            split=split,
            target_n=target_n,
            seed=seed,
            role=role,
            name=name,
            out_img_dir=out_img_dir,
            lossless=lossless,
            cache_dir=cache_dir,
        )

    load_kwargs: Dict[str, Any] = {
        "split": split,
        "streaming": streaming,
    }
    if cache_dir:
        load_kwargs["cache_dir"] = cache_dir

    # Load dataset (with optional fallback repo only if configured explicitly)
    try:
        if hf_config:
            ds = load_dataset(hf_id, hf_config, **load_kwargs)
        else:
            ds = load_dataset(hf_id, **load_kwargs)
    except Exception:
        fallback = spec.get("fallback_hf_id")
        if not fallback or name != "gqa":
            raise
        return _load_gqa_paired_streaming(
            hf_id=fallback,
            inst_config="testdev_balanced_instructions",
            images_config="testdev_balanced_images",
            split="testdev",
            target_n=target_n,
            seed=seed,
            role=role,
            name=name,
            out_img_dir=out_img_dir,
            lossless=lossless,
            cache_dir=cache_dir,
        )

    rng = random.Random(seed)
    selected_rows: List[Dict[str, Any]] = []

    if streaming:
        # For deterministic sampling without downloading entire giant shards:
        # take a modest buffer when running full subset; take directly for tiny dry-runs.
        pool_target = target_n if target_n <= 10 else min(target_n * 3, 2500)
        pool: List[Dict[str, Any]] = []
        for row in ds:
            if require_image and row.get("image") is None:
                continue
            pool.append(row)
            if len(pool) >= pool_target:
                break
        if len(pool) > target_n:
            rng.shuffle(pool)
            selected_rows = pool[:target_n]
        else:
            selected_rows = pool
    else:
        indices = list(range(len(ds)))
        if len(indices) > target_n:
            rng.shuffle(indices)
            indices = sorted(indices[:target_n])
        for i in indices:
            row = ds[i]
            if require_image and row.get("image") is None:
                continue
            selected_rows.append(row)
            if len(selected_rows) >= target_n:
                break

    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(tqdm(selected_rows, desc=f"Saving {name}")):
        sample_id, question, options, answer, meta, raw_img = _extract_row_fields(name, row, idx)
        if raw_img is None:
            continue
        img = _decode_image(raw_img, hf_id=hf_id, cache_dir=cache_dir)
        safe_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in sample_id)[:64]
        img_path = _save_image(img, out_img_dir / f"{len(records):05d}_{safe_id}.{ext}", lossless=lossless)
        records.append(
            {
                "id": sample_id,
                "dataset": name,
                "role": role,
                "split": split,
                "image_path": str(img_path),
                "question": question,
                "options": options,
                "answer": answer,
                "meta": meta,
            }
        )

    if not records:
        raise RuntimeError(f"Dataset '{name}' ({hf_id}, split={split}) produced 0 valid records.")

    return records
