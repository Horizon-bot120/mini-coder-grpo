"""rollout.py —— 用 HuggingFace 模型批量采样 G 条候选解，记录 old_logp。

为什么要单独做一个 rollout 函数？
    GRPO/PPO 的核心要求：sampling 时刻的 log_prob (old_logp) 必须冻结，
    后续优化器更新 π_new 时的新 log_prob 才有意义（ratio = exp(new - old)）。
    所以 rollout 必须在 torch.no_grad() 下做，并把 old_logp 保存为 detach 张量。

返回字段：
    sequences:    (G, prompt_len + gen_len)  完整 token 序列
    response_ids: (G, gen_len)               只含生成部分
    response_mask:(G, gen_len)               1=有效 token，0=padding（生成结束后）
    old_logp:    (G, gen_len)                每个生成 token 的 log π_old
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizer


@dataclass
class RolloutBatch:
    sequences: torch.Tensor       # (G, L_total) Long
    response_ids: torch.Tensor    # (G, L_gen)   Long
    response_mask: torch.Tensor   # (G, L_gen)   Float, 1/0
    old_logp: torch.Tensor        # (G, L_gen)   Float (detached)
    prompt_len: int


@torch.no_grad()
def rollout(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompt: str,
    group_size: int = 4,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    device: str = "cpu",
) -> RolloutBatch:
    """对单个 prompt 采样 group_size 条续写。"""
    model.eval()
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = enc.input_ids                                    # (1, P)
    prompt_len = input_ids.shape[1]
    # 复制 G 份
    input_ids = input_ids.repeat(group_size, 1)                  # (G, P)
    attention_mask = enc.attention_mask.repeat(group_size, 1)    # (G, P)

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        eos_id = tokenizer.pad_token_id

    generated = input_ids
    log_probs_list = []
    finished = torch.zeros(group_size, dtype=torch.bool, device=device)

    past_key_values = None
    cur_input = input_ids
    cur_mask = attention_mask

    for step in range(max_new_tokens):
        out = model(
            input_ids=cur_input,
            attention_mask=cur_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = out.logits[:, -1, :] / max(1e-6, temperature)   # (G, V)
        past_key_values = out.past_key_values

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)     # (G, 1)
        log_p = F.log_softmax(logits, dim=-1).gather(-1, next_token).squeeze(-1)  # (G,)

        # 已完成的样本继续填 pad，不参与梯度
        next_token = torch.where(finished.unsqueeze(-1), torch.full_like(next_token, eos_id), next_token)
        log_p = torch.where(finished, torch.zeros_like(log_p), log_p)

        log_probs_list.append(log_p)
        generated = torch.cat([generated, next_token], dim=1)

        finished = finished | (next_token.squeeze(-1) == eos_id)
        cur_input = next_token
        cur_mask = torch.cat([cur_mask, torch.ones_like(next_token)], dim=1)

        if finished.all():
            break

    response_ids = generated[:, prompt_len:]                     # (G, L_gen)
    old_logp = torch.stack(log_probs_list, dim=1)                # (G, L_gen)

    # response_mask: 第一个 EOS 之前（含）算有效；后面 pad 不算
    response_mask = (response_ids != eos_id).float()
    # 第一个 eos 自身也保留为有效 token，其后才是无效
    eos_pos = (response_ids == eos_id).float().cumsum(dim=1)
    response_mask = (eos_pos <= 1).float()
    # 但若一直没出现 eos，eos_pos 全 0，全部有效
    return RolloutBatch(
        sequences=generated.detach(),
        response_ids=response_ids.detach(),
        response_mask=response_mask.detach(),
        old_logp=old_logp.detach(),
        prompt_len=prompt_len,
    )


def decode_responses(tokenizer, response_ids: torch.Tensor) -> list[str]:
    return [tokenizer.decode(r, skip_special_tokens=True) for r in response_ids]
