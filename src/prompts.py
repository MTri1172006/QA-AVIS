"""Single source of truth for Prompt templates (CoT Option A) across all methods.

Rule 2 (Strict Apples-to-Apples): Vanilla, Down-sample, AVIS-repro, FOCUS-repro,
and QA-AVIS MUST call these helpers so prompt wording and max_new_tokens stay identical.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def format_options(options: Optional[List[str]]) -> str:
    """Format multiple-choice options as '(A) ...\\n(B) ...'."""
    if not options:
        return ""
    lines: List[str] = []
    for i, opt in enumerate(options):
        opt_str = str(opt).strip()
        label = LETTERS[i] if i < len(LETTERS) else str(i)
        # Avoid duplicating label if already prefixed like "(A)" or "A."
        if opt_str.startswith(f"({label})") or opt_str.startswith(f"{label}."):
            lines.append(opt_str)
        else:
            lines.append(f"({label}) {opt_str}")
    return "\n".join(lines)


def get_task_prompt_config(dataset_name: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """Return {mode, suffix, max_new_tokens} for a given dataset under Option A."""
    strategy = config["prompt_strategy"]
    dataset_mode = strategy["dataset_mode"]
    templates = strategy["templates"]
    if dataset_name not in dataset_mode:
        raise KeyError(
            f"Dataset '{dataset_name}' not configured in prompt_strategy.dataset_mode. "
            f"Known keys: {sorted(dataset_mode.keys())}"
        )
    mode = dataset_mode[dataset_name]
    tpl = templates[mode]
    return {
        "strategy": strategy.get("name", "option_a"),
        "mode": mode,
        "suffix": tpl["suffix"],
        "max_new_tokens": int(tpl["max_new_tokens"]),
    }


def build_user_prompt(
    question: str,
    dataset_name: str,
    config: Dict[str, Any],
    options: Optional[List[str]] = None,
) -> str:
    """Construct the exact user text prompt for a sample."""
    prompt_cfg = get_task_prompt_config(dataset_name, config)
    parts: List[str] = [question.strip()]
    opts_block = format_options(options)
    if opts_block:
        parts.append("Options:\n" + opts_block)
    parts.append(prompt_cfg["suffix"])
    return "\n\n".join(parts)
