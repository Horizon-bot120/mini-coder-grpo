"""reward.py —— 把"代码 + 单测"映射成 [0, 1] 区间的 scalar reward。

设计原则：
    1. **以执行结果为主**：通过率才是真奖励，"看起来像对"不算分。
    2. **反 reward hacking**：用 AST 检查防止 `def f(): pass`、空 return 之类的骗分。
    3. **格式 / 长度小惩罚**：太长 / 不含目标函数定义都给一点点扣分。

reward 组成：
    base    = passed / total                      ∈ [0, 1]
    hack_p  = 0.5 if 函数体显著为空 else 0
    len_p   = max(0, len_chars - 1024) * 1e-4
    reward  = clip( base - hack_p - len_p, 0, 1 )
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

from .sandbox import run_in_sandbox


@dataclass
class RewardBreakdown:
    base: float
    hack_penalty: float
    length_penalty: float
    final: float
    info: dict


def _is_trivial_function(code: str, entry_point: str | None) -> bool:
    """检测是否是 reward hacking 常见手法：函数体只有 pass / return None。"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if entry_point is not None and node.name != entry_point:
                continue
            body = node.body
            # 只有 docstring 也算 trivial
            non_doc = [n for n in body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
            if not non_doc:
                return True
            if len(non_doc) == 1:
                only = non_doc[0]
                if isinstance(only, ast.Pass):
                    return True
                if isinstance(only, ast.Return) and (only.value is None
                        or (isinstance(only.value, ast.Constant) and only.value.value is None)):
                    return True
    return False


def compute_reward(
    code: str,
    tests: list[str],
    entry_point: str | None = None,
    timeout_sec: float = 3.0,
) -> RewardBreakdown:
    sb = run_in_sandbox(code, tests, timeout_sec=timeout_sec)
    base = sb["passed"] / max(1, sb["total"])

    hack = 0.5 if _is_trivial_function(code, entry_point) else 0.0
    length_penalty = max(0, len(code) - 1024) * 1e-4

    final = max(0.0, min(1.0, base - hack - length_penalty))
    return RewardBreakdown(
        base=base,
        hack_penalty=hack,
        length_penalty=length_penalty,
        final=final,
        info=sb,
    )


if __name__ == "__main__":
    good = "def add(a, b):\n    return a + b\n"
    bad = "def add(a, b):\n    pass\n"
    tests = ["assert add(1, 2) == 3"]
    print("good:", compute_reward(good, tests, "add"))
    print("bad :", compute_reward(bad, tests, "add"))
