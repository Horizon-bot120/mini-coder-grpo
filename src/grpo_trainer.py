"""grpo_trainer.py —— GRPO 主算法。

整体流程（对应 README 一分钟说明）：
    1. 用 π_old (= 当前模型) 对每个 prompt rollout G 条
    2. 在 sandbox 中跑 tests，得到 G 个 reward
    3. 组内 z-score 算 advantage，复制到每个 token
    4. 用同一批数据多次 PPO 风格更新 π_new

关键改动旋钮：
    config.train.loss_norm = "token"       → DAPO 风格，不被长度稀释
    config.train.loss_norm = "response"    → 原生 GRPO，可对比长度偏置
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .kl import approx_kl
from .reward import compute_reward
from .rollout import RolloutBatch, decode_responses, rollout


@dataclass
class TrainConfig:
    model_name: str
    data_path: str
    max_problems: int
    num_updates: int
    group_size: int
    ppo_epochs: int
    clip_eps: float
    kl_beta: float
    lr: float
    max_new_tokens: int
    temperature: float
    loss_norm: str          # "token" | "response"
    seed: int
    timeout_sec: float
    output_dir: str


def load_problems(path: str, limit: int) -> list[dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
            if len(items) >= limit:
                break
    return items


def compute_logp_for_response(
    model,
    sequences: torch.Tensor,        # (G, L_total)
    prompt_len: int,
    response_mask: torch.Tensor,    # (G, L_gen)
) -> torch.Tensor:
    """给定 sequences，重新前向算每个 response token 的 log π。"""
    out = model(input_ids=sequences, attention_mask=torch.ones_like(sequences))
    # logits[:, t] 预测 sequences[:, t+1]
    logits = out.logits[:, :-1, :]                                  # (G, L_total-1, V)
    targets = sequences[:, 1:]                                       # (G, L_total-1)
    log_probs_full = F.log_softmax(logits, dim=-1)                   # (G, L_total-1, V)
    token_logp = log_probs_full.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (G, L_total-1)

    # response 部分对应的位置：targets index 从 prompt_len-1 开始（预测 prompt_len 位置的 token）
    start = prompt_len - 1
    end = start + response_mask.shape[1]
    return token_logp[:, start:end]                                  # (G, L_gen)


def normalize_loss(per_token_loss: torch.Tensor, mask: torch.Tensor, mode: str) -> torch.Tensor:
    """选择损失聚合方式。"""
    if mode == "token":
        # token-level mean：每个有效 token 权重相同（DAPO 风格）
        return (per_token_loss * mask).sum() / mask.sum().clamp(min=1.0)
    elif mode == "response":
        # response-level mean：先在 token 维 mean，再在 response 维 mean（原生 GRPO 易长度偏置）
        per_resp = (per_token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return per_resp.mean()
    else:
        raise ValueError(f"Unknown loss_norm: {mode}")


def grpo_step(
    policy,
    ref_model,
    tokenizer,
    problem: dict,
    cfg: TrainConfig,
    device: str,
) -> dict:
    # ---- 1) rollout (π_old, frozen) ----
    batch: RolloutBatch = rollout(
        policy, tokenizer, problem["prompt"],
        group_size=cfg.group_size,
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
        device=device,
    )
    responses = decode_responses(tokenizer, batch.response_ids)

    # ---- 2) reward ----
    rewards = []
    pass_count = 0
    for resp in responses:
        # 把 prompt + response 拼起来作为完整代码
        full_code = problem["prompt"] + resp
        rb = compute_reward(full_code, problem["tests"], problem.get("entry_point"), timeout_sec=cfg.timeout_sec)
        rewards.append(rb.final)
        if rb.base >= 1.0:
            pass_count += 1
    rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device)

    # ---- 3) 组内 z-score advantage ----
    if rewards_t.std() < 1e-8:
        advantages = torch.zeros_like(rewards_t)
    else:
        advantages = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-8)
    adv_token = advantages.unsqueeze(1).expand_as(batch.old_logp)    # (G, L_gen)

    # ---- 4) PPO 风格多 epoch 更新 ----
    optimizer = grpo_step.optimizer  # type: ignore[attr-defined]
    last_loss = 0.0
    last_kl = 0.0
    for _ in range(cfg.ppo_epochs):
        new_logp = compute_logp_for_response(
            policy, batch.sequences, batch.prompt_len, batch.response_mask
        )
        with torch.no_grad():
            ref_logp = compute_logp_for_response(
                ref_model, batch.sequences, batch.prompt_len, batch.response_mask
            )

        ratio = torch.exp(new_logp - batch.old_logp)
        surr1 = ratio * adv_token
        surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv_token
        policy_loss = -torch.min(surr1, surr2)

        kl = approx_kl(new_logp, ref_logp)
        per_token = policy_loss + cfg.kl_beta * kl

        loss = normalize_loss(per_token, batch.response_mask, cfg.loss_norm)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        last_loss = float(loss.item())
        last_kl = float((kl * batch.response_mask).sum().item() / batch.response_mask.sum().clamp(min=1).item())

    return {
        "loss": last_loss,
        "kl": last_kl,
        "reward_mean": float(rewards_t.mean().item()),
        "reward_max": float(rewards_t.max().item()),
        "pass_rate": pass_count / cfg.group_size,
        "avg_resp_len": float(batch.response_mask.sum(dim=1).float().mean().item()),
    }


def train(cfg: TrainConfig):
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[init] loading {cfg.model_name} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    policy = AutoModelForCausalLM.from_pretrained(cfg.model_name).to(device)
    ref_model = AutoModelForCausalLM.from_pretrained(cfg.model_name).to(device)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()

    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr)
    grpo_step.optimizer = optimizer  # type: ignore[attr-defined]

    problems = load_problems(cfg.data_path, cfg.max_problems)
    print(f"[init] loaded {len(problems)} problems")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "train_log.jsonl"
    with open(log_path, "w") as f:
        f.write("")

    for upd in range(cfg.num_updates):
        problem = problems[upd % len(problems)]
        stats = grpo_step(policy, ref_model, tokenizer, problem, cfg, device)
        stats["update"] = upd + 1
        stats["task_id"] = problem.get("task_id", "?")

        with open(log_path, "a") as f:
            f.write(json.dumps(stats) + "\n")

        print(
            f"[{upd+1:03d}/{cfg.num_updates}] task={stats['task_id']:<12s} "
            f"reward={stats['reward_mean']:.3f} (max={stats['reward_max']:.2f}) "
            f"pass={stats['pass_rate']:.2f} kl={stats['kl']:.4f} "
            f"len={stats['avg_resp_len']:.1f} loss={stats['loss']:+.4f}"
        )

    # 保存最终 ckpt
    ckpt = out_dir / "last.pt"
    torch.save(policy.state_dict(), ckpt)
    print(f"[done] saved {ckpt}")
