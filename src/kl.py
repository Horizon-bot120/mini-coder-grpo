"""kl.py —— 计算 KL(π_new ‖ π_ref) 的 per-token 近似。

实现选择：
    完整 KL 需要在词表维上求和，开销不小。这里用一个 RLHF/GRPO 常用的 unbiased estimator：
        kl_t ≈ exp(logp_ref_t - logp_new_t) - (logp_ref_t - logp_new_t) - 1
    它对 KL 的期望无偏，且数值上恒 >= 0，比 (logp_new - logp_ref) 更稳。
    （来源：John Schulman, "Approximating KL Divergence" 博客）
"""

from __future__ import annotations

import torch


def approx_kl(logp_new: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """逐 token 近似 KL，shape 与输入相同。"""
    log_ratio = logp_ref - logp_new
    return log_ratio.exp() - log_ratio - 1.0
