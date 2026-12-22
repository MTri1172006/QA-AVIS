"""Shared utilities for QA-AVIS: seeding, hardware detection, VRAM cleanup, IO."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_hf_cache(cache_dir: Optional[str]) -> None:
    if not cache_dir:
        return
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("HF_HOME", cache_dir)
    os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(cache_dir, "datasets"))
    os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(cache_dir, "transformers"))


def set_seed(seed: int = 42) -> None:
    """Fix seeds across Python, NumPy, and PyTorch (Rule 3: Reproducibility)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def detect_hardware() -> Dict[str, Any]:
    """Collect runtime hardware and library metadata without mocking."""
    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
        "torch_version": None,
        "transformers_version": None,
        "flash_attn_installed": False,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            info["gpu_count"] = count
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                info["gpus"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "major": props.major,
                        "minor": props.minor,
                        "total_vram_gb": round(props.total_memory / (1024**3), 3),
                        "multi_processor_count": props.multi_processor_count,
                    }
                )
    except ImportError:
        pass

    try:
        import transformers

        info["transformers_version"] = transformers.__version__
    except ImportError:
        pass

    try:
        import flash_attn  # noqa: F401

        info["flash_attn_installed"] = True
    except ImportError:
        info["flash_attn_installed"] = False

    return info


def select_dtype_and_attn(hw_info: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """Select optimal (torch_dtype_str, attn_implementation) for the current GPU.

    - Turing (e.g., Tesla T4, sm_75): float16 + sdpa (no native BF16 tensor cores or FA-2)
    - Ampere/Ada/Hopper (sm_80+): bfloat16 + flash_attention_2 if installed, else sdpa
    - CPU fallback: float32 + eager
    """
    if hw_info is None:
        hw_info = detect_hardware()

    if not hw_info.get("cuda_available") or not hw_info.get("gpus"):
        return "float32", "eager"

    primary = hw_info["gpus"][0]
    major = int(primary.get("major", 0))
    if major >= 8:
        attn = "flash_attention_2" if hw_info.get("flash_attn_installed") else "sdpa"
        return "bfloat16", attn
    return "float16", "sdpa"


def resolve_torch_dtype(dtype_str: str):
    import torch

    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_str not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_str}")
    return mapping[dtype_str]


def cleanup_cuda() -> None:
    """Release cached CUDA memory between samples (Rule 6)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def get_vram_stats_gb() -> Dict[str, Any]:
    """Return current allocated / reserved / peak VRAM per CUDA device in GB."""
    stats: Dict[str, Any] = {}
    try:
        import torch

        if not torch.cuda.is_available():
            return stats
        for idx in range(torch.cuda.device_count()):
            stats[f"cuda:{idx}"] = {
                "allocated_gb": round(torch.cuda.memory_allocated(idx) / (1024**3), 4),
                "reserved_gb": round(torch.cuda.memory_reserved(idx) / (1024**3), 4),
                "max_allocated_gb": round(torch.cuda.max_memory_allocated(idx) / (1024**3), 4),
            }
    except ImportError:
        pass
    return stats


def save_json(path: str | Path, data: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return out


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def append_jsonl(path: str | Path, row: Dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
