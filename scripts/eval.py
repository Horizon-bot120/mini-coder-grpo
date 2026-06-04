"""scripts/eval.py —— 评测入口。

用法：
    python scripts/eval.py --ckpt out/last.pt
    python scripts/eval.py                       # 不传 ckpt 则评测原始模型
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval import evaluate            # noqa: E402
from src.utils import load_config        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    evaluate(
        model_name=cfg.model_name,
        ckpt_path=args.ckpt,
        data_path=cfg.data_path,
        max_problems=cfg.max_problems,
        max_new_tokens=cfg.max_new_tokens,
        temperature=0.7,
        timeout_sec=cfg.timeout_sec,
    )


if __name__ == "__main__":
    main()
