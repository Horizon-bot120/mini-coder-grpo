"""scripts/train.py —— 训练入口。

用法：
    python scripts/train.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 让 `python scripts/train.py` 也能 import src.*
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.grpo_trainer import train      # noqa: E402
from src.utils import load_config        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    print("[config]", cfg)
    train(cfg)


if __name__ == "__main__":
    main()
