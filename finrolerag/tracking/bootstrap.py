"""
共享 bootstrap 助手, 用于仓库脚本:

- 从脚本路径解析项目根
- 一次性添加标准 import 路径
- 避免在多个脚本中重复 `sys.path.insert` 样板代码
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable


def resolve_project_root(current_file: str, levels_up: int) -> Path:
    """
    Resolve the repository root from the current script file.

    `levels_up` counts directory depth from the file's parent directory.
    For `scripts/phase3_analysis/run_phase3_full_eval.py` with `levels_up=2`:
        parent=phase3_analysis -> scripts -> FinRoleRAG
    """
    root = Path(current_file).resolve().parent
    for _ in range(levels_up):
        root = root.parent
    return root


def bootstrap_project_paths(
    current_file: str,
    *,
    levels_up: int,
    extra_relative_paths: Iterable[str] | None = None,
) -> Path:
    """
    Insert the project root and standard extra paths into sys.path.

    flat-layout: 包在仓库根, 插入 `<project_root>` 即可 `import finrolerag`。
    """
    project_root = resolve_project_root(current_file, levels_up)
    candidate_paths = [
        project_root,
    ]

    for relative_path in extra_relative_paths or []:
        candidate_paths.append(project_root / relative_path)

    for candidate in candidate_paths:
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)

    return project_root
