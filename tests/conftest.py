"""pytest 共享配置: 把仓库根与 scripts/ 加入 import 路径.

- 根    : 让 `import finrolerag` 在未 `pip install -e .` 时也可用 (flat-layout).
- scripts/: 让 run_eval.py 等顶层脚本可被冒烟测试 import.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
