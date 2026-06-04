# mini-coder-grpo

> 用 GRPO（含 DAPO 改进）让一个小代码模型学会"写出能通过单测的 Python 代码"。
> 这是 [rl_tutorial/05_grpo.py](../Downloads/rl_tutorial/05_grpo.py) 的"真实 LLM 版"——把玩具策略换成 HuggingFace 模型，把玩具 reward 换成代码执行单测。

## 目录结构

```
mini-coder-grpo/
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml              # 训练超参
├── data/
│   └── toy_problems.jsonl        # 5 道极简题目，用来快速验证 pipeline
├── src/
│   ├── __init__.py
│   ├── sandbox.py                # subprocess + timeout 安全执行
│   ├── reward.py                 # 单测通过率 + 格式 + 长度惩罚 + AST 反 hacking
│   ├── rollout.py                # 用 HF 模型批量采样 G 条回答
│   ├── kl.py                     # KL(π_new ‖ π_ref) per-token
│   ├── grpo_trainer.py           # 主算法：组内 z-score + PPO clip
│   ├── eval.py                   # pass@1 计算
│   └── utils.py
├── scripts/
│   ├── train.py                  # 训练入口
│   └── eval.py                   # 评测入口
└── notebooks/
    └── analysis.ipynb            # （留空）训练曲线/bad case 分析
```

## 一分钟读懂它在干嘛

```
1. 输入：一道 Python 题目（题干 + 一组 hidden tests）
2. 模型采样 G 条候选解
3. 每条解放进 sandbox 里跑 test → 拿到 reward r_i ∈ [0, 1]
4. 组内 z-score 算 advantage：A_i = (r_i - mean) / (std + eps)
5. PPO clip + KL 更新模型：把"组里相对好"的解的 token 概率提升
6. 回到 1
```

数学跟 PPO 一样，**唯一改动是 advantage 不再来自 Critic，而是组内打分**。
这就是 GRPO。再加 token-level loss、Clip-Higher、Overlong Filtering 等就成了 DAPO。

## 快速上手（CPU 也能跑通 demo）

```bash
cd /Users/bytedance/Documents/mini-coder-grpo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 用 GPT-2 small（124M，CPU 也能跑）跑一次完整训练循环，验证 pipeline
python scripts/train.py --config configs/default.yaml

# 评测 pass@1
python scripts/eval.py --ckpt out/last.pt
```

> 注：默认配置用 `gpt2`（124M）+ 5 道玩具题，跑 30 分钟左右能看到 reward 上升曲线。
> 真正训练 code 任务请换成 `Qwen/Qwen2.5-Coder-0.5B` 并接入 HumanEval/MBPP（在 `data/` 下加数据即可）。

## 关键工程点（面试可讲）

1. **Sandbox 安全执行**
   - subprocess 隔离 + 超时 + 内存限制
   - 防止生成代码 `rm -rf /` / 死循环

2. **Reward Hacking 防御**
   - AST 检查：函数体不能为空、必须有 return
   - 防止模型输出 `def f(): pass` 骗 reward

3. **长度偏置 vs token-level loss**
   - `configs/default.yaml` 里 `loss_norm: "token"` 切换 DAPO 风格
   - 对比 `loss_norm: "response"` 看错答案的长度爆炸现象

4. **KL 系数 β**
   - 太小 → 模型跑偏胡言乱语
   - 太大 → 学不动
   - 在 `configs` 里改 `kl_beta` 自己试

## 公式速记

```
GRPO loss = - E[ min(ratio · A, clip(ratio, 1±ε) · A) - β · KL(π_new ‖ π_ref) ]
其中:
  ratio    = exp(log π_new - log π_old)
  A_i      = (r_i - mean(r)) / (std(r) + eps)
  r_i      = pass_rate(generated_code, hidden_tests)
```

## License

仅供学习使用。
