"""utils.py —— 加载 yaml 配置等小工具。"""

from __future__ import annotations

from pathlib import Path

import yaml

from .grpo_trainer import TrainConfig


def load_config(path: str) -> TrainConfig:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    return TrainConfig(
        model_name=raw["model"]["name"],
        data_path=raw["data"]["path"],
        max_problems=int(raw["data"]["max_problems"]),
        num_updates=int(raw["train"]["num_updates"]),
        group_size=int(raw["train"]["group_size"]),
        ppo_epochs=int(raw["train"]["ppo_epochs"]),
        clip_eps=float(raw["train"]["clip_eps"]),
        kl_beta=float(raw["train"]["kl_beta"]),
        lr=float(raw["train"]["lr"]),
        max_new_tokens=int(raw["train"]["max_new_tokens"]),
        temperature=float(raw["train"]["temperature"]),
        loss_norm=str(raw["train"]["loss_norm"]),
        seed=int(raw["train"]["seed"]),
        timeout_sec=float(raw["sandbox"]["timeout_sec"]),
        output_dir=str(raw["output_dir"]),
    )
