"""Gate 0.1 — Environment, VRAM, precision/attention backend & Qwen2.5-VL smoke test.

Mandatory flags:
  --max_samples 5  (Dry-Run First rule)

Outputs:
  results/gate0_env_info.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (  # noqa: E402
    cleanup_cuda,
    detect_hardware,
    ensure_hf_cache,
    get_vram_stats_gb,
    load_config,
    resolve_torch_dtype,
    save_json,
    select_dtype_and_attn,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QA-AVIS Gate 0 environment & model check")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "gate0_config.yaml"))
    parser.add_argument("--max_samples", type=int, default=5, help="Number of synthetic forward-pass checks")
    parser.add_argument("--skip_model", action="store_true", help="Only inspect hardware & libraries")
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    ensure_hf_cache(cfg.get("paths", {}).get("hf_cache_dir"))

    hw_info = detect_hardware()
    dtype_str, attn_impl = select_dtype_and_attn(hw_info)

    report = {
        "gate": "gate0_env_check",
        "seed": int(cfg.get("seed", 42)),
        "backbone": cfg["backbone"]["primary"],
        "selected_dtype": dtype_str,
        "selected_attn_implementation": attn_impl,
        "hardware": hw_info,
        "model_check": None,
    }

    print(f"[Gate 0] Hardware: {hw_info['gpu_count']} GPU(s) | dtype={dtype_str} | attn={attn_impl}")
    for gpu in hw_info["gpus"]:
        print(f"  - cuda:{gpu['index']} {gpu['name']} (sm_{gpu['major']}{gpu['minor']}, {gpu['total_vram_gb']} GB)")

    if not args.skip_model:
        import torch
        from PIL import Image
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        model_id = cfg["backbone"]["primary"]
        torch_dtype = resolve_torch_dtype(dtype_str)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=cfg["backbone"].get("min_pixels"),
            max_pixels=cfg["backbone"].get("max_pixels"),
        )
        load_kwargs = {
            "torch_dtype": torch_dtype,
            "attn_implementation": attn_impl,
            "device_map": "auto" if torch.cuda.is_available() else None,
        }
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
        model.eval()
        load_sec = time.perf_counter() - t0
        idle_vram = get_vram_stats_gb()
        print(f"[Gate 0] Loaded {model_id} in {load_sec:.2f}s | Idle VRAM: {idle_vram}")

        latencies = []
        nan_found = False
        n_checks = max(1, int(args.max_samples))
        dummy_img = Image.new("RGB", (448, 448), color=(128, 128, 128))

        for i in range(n_checks):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": dummy_img},
                        {"type": "text", "text": "What color is this image? Answer in one word."},
                    ],
                }
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            target_device = next(model.parameters()).device
            inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.no_grad():
                outputs = model(**inputs, use_cache=False)
                logits = outputs.logits
                if not torch.isfinite(logits).all():
                    nan_found = True
                    raise FloatingPointError(
                        f"Non-finite (NaN/Inf) logits detected in forward pass check #{i + 1}!"
                    )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies.append(round(time.perf_counter() - ts, 4))

            del outputs, logits, inputs
            cleanup_cuda()

        peak_vram = get_vram_stats_gb()
        avg_lat = round(sum(latencies) / len(latencies), 4)
        report["model_check"] = {
            "status": "PASS",
            "model_id": model_id,
            "load_time_sec": round(load_sec, 3),
            "idle_vram_gb": idle_vram,
            "peak_vram_gb": peak_vram,
            "forward_checks": n_checks,
            "forward_latencies_sec": latencies,
            "avg_forward_latency_sec": avg_lat,
            "non_finite_logits": nan_found,
        }
        print(f"[Gate 0] Forward check ({n_checks}x) PASSED | avg={avg_lat}s | peak_vram={peak_vram}")

    out_path = Path(args.output) if args.output else Path(cfg["paths"]["results_dir"]) / "gate0_env_info.json"
    save_json(out_path, report)
    print(f"[Gate 0] Saved environment report to {out_path}")


if __name__ == "__main__":
    main()
