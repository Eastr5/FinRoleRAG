"""Phase 2/3 项目主推方法: 完整 ours + 静态角色 + routed + 5 个消融 + 结构感知.

包含:
- retrieval: RoleAwareRetriever (迁自 scripts/phase2_role_structured/role_aware_retrieval.py)
- full: OursFullMethod (name="ours")
- static_role: OursStaticRoleMethod (name="ours_static_role")
- routed: OursRoutedMethod (name="ours_routed")
- ablations: 5 个消融类 (name="ours_no_role"/"ours_no_action"/"ours_no_condition"/"ours_no_transition"/"ours_no_graph")
- structure_aware: OursStructureAwareMethod (name="ours_structure_aware", HyperGraphPro-inspired)
"""

from __future__ import annotations

from . import (  # noqa: F401  触发 register_method 副作用
    ablations,
    directional,
    directional_routed,
    full,
    routed,
    static_role,
    static_role_rerank,
    structure_aware,
)

__all__ = [
    "RoleAwareRetriever",
    "OursFullMethod",
    "OursStaticRoleMethod",
    "OursStaticRoleRerankMethod",
    "OursRoutedMethod",
    "OursNoRoleMethod",
    "OursNoActionMethod",
    "OursNoConditionMethod",
    "OursNoTransitionMethod",
    "OursNoGraphMethod",
    "OursStructureAwareMethod",
]
