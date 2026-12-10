"""
项目路径与数据集目录常量.

只读模块, 任何 IO 副作用集中在 `load_env()`.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlsplit


# paths.py 位于 finrolerag/config/ (flat-layout, 包在仓库根), 仓库根在上 2 层.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# LLM / embedding endpoint 的默认 base URL (与 config/llm.py 保持一致).
# 这些都是国内直连 IP 或国内云服务, 不应经过本地代理 (Clash 等).
_DIRECT_BASE_URL_ENV_KEYS = (
    "LLM_BASE_URL",
    "YY_BASE_URL",
    "P7_BASE_URL",
    "EMBEDDING_BASE_URL",
    "RERANK_BASE_URL",
    "SILICONFLOW_BASE_URL",
    "DASHSCOPE_BASE_URL",
    "DEEPSEEK_BASE_URL",
    "XIAOMI_BASE_URL",
)
_DIRECT_BASE_URL_DEFAULTS = (
    "https://api.siliconflow.cn/v1",                      # 硅基流动 embedding / rerank
    "https://dashscope.aliyuncs.com/compatible-mode/v1",  # 阿里百炼 embedding / Qwen
    "https://api.deepseek.com",                           # DeepSeek 官方接口
)


def _merge_no_proxy(existing: str, base_urls: list[str]) -> str:
    """把 base_urls 的 host 合并进 NO_PROXY 列表 (去重, 保留原有项).

    纯函数, 不读写 os.environ — 便于离线测试.
    requests 与 httpx (openai SDK 底层) 都按此变量逐项匹配 host 跳过代理。
    """
    items = [p.strip() for p in existing.split(",") if p.strip()]
    seen = {p.lower() for p in items}
    for url in base_urls:
        host = urlsplit(url).hostname
        if host and host.lower() not in seen:
            items.append(host)
            seen.add(host.lower())
    return ",".join(items)


def configure_proxy_bypass() -> str:
    """让 LLM/embedding 请求绕开本地代理 (根治 Clash 间歇性超时).

    把已配置的 endpoint host 追加到 NO_PROXY/no_proxy。这些 endpoint 全是
    国内直连资源, 经过代理只会增加延迟与偶发超时 (实测 dashscope 直连快 13x)。
    其它 host 不受影响, 仍走代理。幂等。
    返回最终的 NO_PROXY 值 (供测试断言)。
    """
    base_urls = [os.environ.get(k, "") for k in _DIRECT_BASE_URL_ENV_KEYS]
    base_urls = [u for u in base_urls if u] + list(_DIRECT_BASE_URL_DEFAULTS)
    merged = _merge_no_proxy(os.environ.get("NO_PROXY", ""), base_urls)
    os.environ["NO_PROXY"] = merged
    os.environ["no_proxy"] = merged
    return merged


def env_values(path: Path) -> dict[str, str]:
    values = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            if key:
                values.setdefault(key, val)
    return values


def load_env(env_file: Path | None = None) -> None:
    """
    将 .env 文件内容加载到 os.environ, 不覆盖已有变量.

    副作用集中: 唯一允许副作用的入口.
    默认读取 <project_root>/.env.
    加载后自动配置代理绕过 (见 configure_proxy_bypass).
    """
    target = env_file or (PROJECT_ROOT / ".env")
    for key, value in env_values(target).items():
        os.environ.setdefault(key, value)
    # 无论 .env 是否存在, 都配置代理绕过 (endpoint 有内置默认值)
    configure_proxy_bypass()


# 启动期副作用唯一出口: 由调用方显式触发
# (旧 src/config.py 是在 import 时隐式触发, 现在改为显式)
DATASETS_DIR = PROJECT_ROOT / "data" / "mini_finrole_eval"
RESULTS_DIR = PROJECT_ROOT / "results"
