"""eval.py —— 加载训练后的模型，跑 pass@1 评测。"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .reward import compute_reward
from .rollout import decode_responses, rollout


def evaluate(
    model_name: str,
    ckpt_path: str | None,
    data_path: str,
    max_problems: int = 5,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
    timeout_sec: float = 3.0,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    if ckpt_path and Path(ckpt_path).exists():
        sd = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(sd)
        print(f"[eval] loaded {ckpt_path}")

    items = []
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    items = items[:max_problems]

    n_pass = 0
    rows = []
    for prob in items:
        batch = rollout(
            model, tokenizer, prob["prompt"],
            group_size=1,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            device=device,
        )
        resp = decode_responses(tokenizer, batch.response_ids)[0]
        full = prob["prompt"] + resp
        rb = compute_reward(full, prob["tests"], prob.get("entry_point"), timeout_sec=timeout_sec)
        ok = rb.base >= 1.0
        n_pass += int(ok)
        rows.append({"task": prob.get("task_id"), "pass": ok, "reward": rb.final})
        print(f"[eval] {prob.get('task_id'):<12s} pass={ok} reward={rb.final:.2f}")

    summary = {"pass@1": n_pass / max(1, len(items)), "n": len(items), "rows": rows}
    print(f"\n[eval] pass@1 = {summary['pass@1']:.3f} ({n_pass}/{len(items)})")
    return summary
