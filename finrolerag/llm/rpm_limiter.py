"""
RPM 限速器 — 预约时间槽机制.

设计:
- 并发请求在锁内快速领取递增的发起时刻 (t0, t0+I, t0+2I, ...),
  锁外各自 sleep 到自己的时刻再发请求。
- 这样并发可以保持高, 而实际发起速率被精确压在限额内,
  且不浪费 (慢调用时自然排队)。
- RPM=0 时为 no-op, 不限速。

用法:
    from finrolerag.llm.rpm_limiter import acquire_rpm_slot
    await acquire_rpm_slot("mimo-v2.5-pro")  # 自动查 RPM 配置
    # ... 发起 HTTP 请求 ...
"""

from __future__ import annotations

import asyncio
import time
from typing import Dict, Tuple

from finrolerag.config.llm import get_provider_rpm


class _RpmLimiter:
    """单供应商的 RPM 限速器 (预约时间槽)."""

    def __init__(self, rpm: int) -> None:
        self.rpm = rpm
        self.interval = 60.0 / rpm  # 两次请求之间的最小间隔 (秒)
        self._lock = asyncio.Lock()
        self._next_slot: float = time.monotonic()  # 下一个可用时间槽
        self._acquire_count: int = 0

    async def acquire(self) -> None:
        """预约一个时间槽, sleep 到该时刻后返回."""
        async with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.interval
            self._acquire_count += 1

        wait = slot - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)


# 全局注册表: provider -> limiter (懒创建)
_limiters: Dict[str, _RpmLimiter | None] = {}
_limiters_lock = asyncio.Lock()


async def _get_limiter(model_name: str) -> _RpmLimiter | None:
    """获取或创建模型对应供应商的限速器. RPM=0 返回 None (不限速)."""
    from finrolerag.config.llm import MODEL_TO_PROVIDER

    provider = MODEL_TO_PROVIDER.get(model_name, "")
    if not provider:
        return None

    # 快速路径: 已创建
    if provider in _limiters:
        return _limiters[provider]

    async with _limiters_lock:
        # double-check
        if provider in _limiters:
            return _limiters[provider]

        rpm = get_provider_rpm(model_name)
        if rpm <= 0:
            limiter = None
        else:
            limiter = _RpmLimiter(rpm)
        _limiters[provider] = limiter
        return limiter


async def acquire_rpm_slot(model_name: str) -> None:
    """在发请求前调用: 预约时间槽并等待.

    RPM=0 的供应商 (YY/DeepSeek) 立即返回, 无额外开销。
    """
    limiter = await _get_limiter(model_name)
    if limiter is not None:
        import os
        _debug = os.environ.get("RPM_DEBUG", "").lower() in ("1", "true", "yes")
        if _debug:
            print(f"[RPM] {model_name} acquire #{limiter._acquire_count+1}, "
                  f"interval={limiter.interval:.3f}s, rpm={limiter.rpm}", flush=True)
        await limiter.acquire()


def reset_limiters() -> None:
    """重置所有限速器 (仅用于测试)."""
    _limiters.clear()
