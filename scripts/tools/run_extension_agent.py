"""thin CLI 入口 — 包装 `python -m finrolerag.agents`.

两种调用方式等价:
  python -m finrolerag.agents check
  python scripts/run_extension_agent.py check

scripts/ 入口存在的意义: 符合本仓库 "scripts/ 里放所有 CLI 入口" 的范式.
"""
from __future__ import annotations

import sys

from finrolerag.tracking.bootstrap import bootstrap_project_paths

# scripts/tools/run_extension_agent.py -> levels_up=2 resolves project root
bootstrap_project_paths(__file__, levels_up=2)

# 委托给 finrolerag.agents.__main__
from finrolerag.agents.__main__ import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main())
