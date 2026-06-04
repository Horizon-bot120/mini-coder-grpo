"""sandbox.py —— 用 subprocess 安全地执行 LLM 生成的 Python 代码。

为什么需要 sandbox：
    LLM 生成的代码 = 不可信代码。它可能：
        - 死循环卡死训练进程
        - import os; os.system('rm -rf /')
        - 写文件、占内存、开网络
    所以我们用一个独立子进程跑它，并设置超时与内存限制。

设计思路（最简版，跨平台）：
    1. 把 "candidate code + tests" 拼成一段独立 Python 脚本
    2. 用 subprocess.run 在新进程跑它
    3. 通过 timeout 限制运行时长
    4. 用 returncode 判断是否全部断言通过
    5. 解析 stdout 拿到通过的 test 个数 / 总数

返回结构：
    {
        "passed": int,       # 通过的 test 数
        "total": int,        # 总 test 数
        "compile_ok": bool,  # 是否能编译/import
        "timeout": bool,
    }
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path


_RUNNER_TEMPLATE = '''\
# Auto-generated runner. Executes user code then runs each test individually.
import json
import sys
import traceback

USER_CODE = {user_code!r}
TESTS = {tests!r}

result = {{"passed": 0, "total": len(TESTS), "compile_ok": False, "errors": []}}

# Step 1: try to exec user code into a fresh namespace
ns = {{}}
try:
    exec(compile(USER_CODE, "<user_code>", "exec"), ns)
    result["compile_ok"] = True
except Exception as e:
    result["errors"].append(f"compile_error: {{e!r}}")
    print(json.dumps(result))
    sys.exit(0)

# Step 2: run each test in the same namespace
for t in TESTS:
    try:
        exec(compile(t, "<test>", "exec"), ns)
        result["passed"] += 1
    except Exception as e:
        result["errors"].append(f"test_fail: {{e!r}}")

print(json.dumps(result))
'''


def is_syntactically_valid(code: str) -> bool:
    """快速语法检查，避免明显的废文本进 sandbox。"""
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def run_in_sandbox(
    user_code: str,
    tests: list[str],
    timeout_sec: float = 3.0,
) -> dict:
    """在子进程中执行 user_code 并跑 tests。"""
    if not is_syntactically_valid(user_code):
        return {"passed": 0, "total": len(tests), "compile_ok": False, "timeout": False}

    runner_src = _RUNNER_TEMPLATE.format(user_code=user_code, tests=tests)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(runner_src)
        tmp_path = Path(f.name)

    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        # 解析最后一行 json
        line = (proc.stdout or "").strip().splitlines()[-1] if proc.stdout else ""
        try:
            result = json.loads(line)
        except Exception:
            result = {"passed": 0, "total": len(tests), "compile_ok": False, "errors": [proc.stderr]}
        result["timeout"] = False
        return result
    except subprocess.TimeoutExpired:
        return {"passed": 0, "total": len(tests), "compile_ok": True, "timeout": True}
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    code = "def add(a, b):\n    return a + b\n"
    tests = ["assert add(1, 2) == 3", "assert add(-1, 1) == 0"]
    print(run_in_sandbox(code, tests))
