"""
LLM 供应商与 Embedding 配置.

支持多供应商自动路由 (均走 OpenAI-compatible `/v1/chat/completions`):
- DeepSeek (默认主评测): `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL`
- DashScope (Qwen 对话 + `text-embedding-v3`): `DASHSCOPE_API_KEY`
- 自定义 OpenAI-compatible 网关 (`YY_*` / `P7_*` / `XIAOMI_*` / `LLM_*`): 按需经环境变量接入

注意: `get_llm_config()` 每次调用时动态读取环境变量,
确保无论 `.env` 何时加载都能拿到正确值.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit


# ============================================================
# 模型注册表 (静态, 不依赖环境变量)
# ============================================================

YY_CHAT_MODELS = {
    "yy_glm":  "智谱GLM (稳定,快)",
    "yy_kimi": "Kimi 月之暗面 (稳定)",
}

P7_CHAT_MODELS = {
    "p7_glm51":   "智谱GLM-5.1, 128K context, 最强但慢",
    "p7_qwen35":  "Qwen2.5-7B, 速度快",
    "p7_gemma4":  "Gemma-4-31B, 平衡",
}

# DeepSeek 官方 API (按 token 收费, 稳定可复现, 并发 500/2500).
# deepseek-chat = V3 非推理模型 (2026/07/24 弃用).
DEEPSEEK_CHAT_MODELS = {
    "deepseek-chat": "DeepSeek-V3 非推理, 简洁 (2026/07/24 弃用前可用)",
}
# DeepSeek V4: 默认推理模型, 经 thinking.disabled 关闭推理后作非推理 reader 使用.
# 可用 DEEPSEEK_THINKING=enabled 环境变量翻转 (用于推理 on/off 对照实验).
# 关闭推理: 闭卷主跑; 开启推理: 量化"推理遮蔽外部结构增益"的对照组.
DEEPSEEK_V4_MODELS = {
    "deepseek-v4-pro": "DeepSeek-V4-pro (推理可控, 并发500)",
    "deepseek-v4-flash": "DeepSeek-V4-flash (推理可控, 并发2500, 更快更省)",
    "deepseek-v4.1-flash": "DeepSeek-V4.1-flash (推理可控; 经 OpenAI 兼容网关)",
}

# 小米 MiMo. 注意: v2.x 默认是推理模型, 本任务 (一句话事实问答) 经
# thinking.type=disabled 关闭推理后使用 (见 MODEL_EXTRA_PARAMS), 避免内部
# 推理掩盖外部角色结构的增益效应。
XIAOMI_CHAT_MODELS = {
    "mimo-v2.5-pro": "小米 MiMo-v2.5-pro (关闭推理后使用)",
}

# 阿里 Qwen via DashScope compatible-mode (跨家族复现用, 复用 embedding 的 DashScope key).
DASHSCOPE_CHAT_MODELS = {
    "qwen-plus": "阿里 Qwen-Plus (非推理, DashScope)",
    "qwen-turbo": "阿里 Qwen-Turbo (非推理, 更快)",
}

# Anthropic Claude via OpenAI 兼容中转 (`CLAUDE_API_KEY` / `CLAUDE_BASE_URL`).
# 注意: Haiku 5.5 / Sonnet 5.5 / Opus 5.5 等拒绝非默认 temperature (400),
# client 对本组模型不传 temperature; 输出因此不可完全复现, 靠多次重复取稳定性.
CLAUDE_CHAT_MODELS = {
    "claude-haiku-5-5": "Claude Haiku 5.5 (自适应推理, 低价)",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
}

# OpenAI GPT via OpenAI 兼容中转 (`GPT_API_KEY` / `GPT_BASE_URL`), 用作交叉核对的第二抽取模型.
GPT_CHAT_MODELS = {
    "gpt-6.2-sol": "GPT-6.2 sol (交叉核对抽取)",
}
MISTRAL_CHAT_MODELS = {
    "deepseek-v4-1-flash-1017": "DeepSeek V4.1 Flash (Mistral)",
    "mistral-small-2603": "Mistral Small 2603",
    "mistral-small-latest": "Mistral Small (rolling alias)",
}

ALL_CHAT_MODELS = {**YY_CHAT_MODELS, **P7_CHAT_MODELS, **DEEPSEEK_CHAT_MODELS,
                   **DEEPSEEK_V4_MODELS, **XIAOMI_CHAT_MODELS, **DASHSCOPE_CHAT_MODELS,
                   **CLAUDE_CHAT_MODELS, **GPT_CHAT_MODELS, **MISTRAL_CHAT_MODELS}

# 模型 -> 供应商路由
MODEL_TO_PROVIDER: dict[str, str] = {}
for _m in YY_CHAT_MODELS:
    MODEL_TO_PROVIDER[_m] = "yy"
for _m in P7_CHAT_MODELS:
    MODEL_TO_PROVIDER[_m] = "p7"
for _m in {**DEEPSEEK_CHAT_MODELS, **DEEPSEEK_V4_MODELS}:
    MODEL_TO_PROVIDER[_m] = "deepseek"
for _m in XIAOMI_CHAT_MODELS:
    MODEL_TO_PROVIDER[_m] = "xiaomi"
for _m in DASHSCOPE_CHAT_MODELS:
    MODEL_TO_PROVIDER[_m] = "dashscope"
for _m in CLAUDE_CHAT_MODELS:
    MODEL_TO_PROVIDER[_m] = "claude"
for _m in GPT_CHAT_MODELS:
    MODEL_TO_PROVIDER[_m] = "gpt"
for _m in MISTRAL_CHAT_MODELS:
    MODEL_TO_PROVIDER[_m] = "mistral"


def supports_temperature(model_name: str) -> bool:
    """新一代 Claude 模型对非默认 temperature 返回 400, 调用时需省略该参数."""
    return MODEL_TO_PROVIDER.get(model_name) != "claude"


def get_model_extra_params(model_name: str) -> dict[str, Any]:
    """供应商/模型特定的额外请求体参数 (合并进 chat/completions payload).

    小米 MiMo v2.x 默认推理, 本任务需关闭: {"thinking": {"type": "disabled"}}.
    实测 reasoning_tokens 由 ~114 降为 0, 输出简洁。
    """
    if model_name in XIAOMI_CHAT_MODELS:
        return {"thinking": {"type": "disabled"}}
    if model_name in DEEPSEEK_V4_MODELS:
        # 默认关闭推理 (闭卷主跑); DEEPSEEK_THINKING=enabled 翻转用于对照实验
        mode = os.environ.get("DEEPSEEK_THINKING", "disabled").strip().lower()
        if mode not in ("enabled", "disabled"):
            mode = "disabled"
        return {"thinking": {"type": mode}}
    if model_name in CLAUDE_CHAT_MODELS:
        # 默认显式开启自适应思考; CLAUDE_READER_THINKING=disabled 可关 (Haiku 5.5 仅在 effort<=high 时允许关闭)
        # CLAUDE_READER_EFFORT=low|medium|high|xhigh|max 可选, 不设则用模型默认 (Haiku 5.5 为 medium)
        mode = os.environ.get("CLAUDE_READER_THINKING", "adaptive").strip().lower()
        extra: dict[str, Any] = {"thinking": {"type": "disabled" if mode == "disabled" else "adaptive"}}
        effort = os.environ.get("CLAUDE_READER_EFFORT", "").strip().lower()
        if effort:
            extra["output_config"] = {"effort": effort}
        return extra
    if model_name.startswith("qwen3"):
        # Qwen3.x 默认推理; 与 DeepSeek 对齐关闭推理, QWEN_THINKING=enabled 可翻转
        return {"enable_thinking": os.environ.get("QWEN_THINKING", "disabled").strip().lower() == "enabled"}
    return {}


# 供应商请求速率上限 (RPM, requests per minute). 0 = 不限速.
# 小米 MiMo 官方标称 RPM=100, 但 Token Plan 账户实际限流远低于此.
# 实测 (干净窗口, 限速器精确控速): 60 RPM -> 60% 失败; 20 RPM -> 39/40 成功 (2%).
# 取 20 (实测可持续上限), 配合 client 的 5 次重试 + 429 退避, 终误差 <1%.
# 全量 14 方法 x 541 题约 6.3h。可被 XIAOMI_RPM 环境变量覆盖。
_PROVIDER_RPM_DEFAULTS: dict[str, int] = {
    "xiaomi": 20,
}


def get_provider_rpm(model_name: str) -> int:
    """返回模型所属供应商的 RPM 上限 (0=不限速). 可被 <PROVIDER>_RPM 环境变量覆盖.

    动态读取环境变量, 与 get_llm_config 一致。
    """
    provider = MODEL_TO_PROVIDER.get(model_name)
    if not provider:
        return 0
    env_val = os.environ.get(f"{provider.upper()}_RPM")
    if env_val is not None:
        try:
            return max(0, int(env_val))
        except ValueError:
            pass
    return _PROVIDER_RPM_DEFAULTS.get(provider, 0)


# ============================================================
# 供应商配置 (动态读取环境变量)
# ============================================================

_SILICONFLOW_URL = "https://api.siliconflow.cn/v1"
_DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def clean_api_key(value: str | None) -> str:
    key = (value or "").strip()
    return "" if key.lower().startswith("your_") else key


def is_no_auth_endpoint(base_url: str) -> bool:
    hosts = {"localhost", "127.0.0.1", "::1"}
    hosts.update(h.strip().lower() for h in os.getenv("LLM_NO_AUTH_HOSTS", "").split(",") if h.strip())
    return urlsplit(base_url).hostname in hosts


def _endpoint(variable: str, default: str = "") -> str:
    return os.getenv(variable, "").strip().rstrip("/") or default


def _get_provider_config(provider: str) -> dict[str, str]:
    """动态读取供应商配置, 确保拿到最新的环境变量值."""
    if provider == "mistral":
        return {"base_url": _endpoint("MISTRAL_BASE_URL"),
                "api_key": clean_api_key(os.getenv("MISTRAL_API_KEY"))}
    if provider == "yy":
        generic_url = _endpoint("LLM_BASE_URL")
        base_url = _endpoint("YY_BASE_URL", generic_url)
        return {
            "base_url": base_url,
            "api_key": clean_api_key(os.getenv("YY_API_KEY"))
            or (os.getenv("LLM_API_KEY", "") if base_url == generic_url else ""),
        }
    if provider == "p7":
        return {
            "base_url": os.environ.get("P7_BASE_URL", os.environ.get("LLM_BASE_URL", "")),
            "api_key": os.environ.get("P7_API_KEY", ""),
        }
    if provider == "dashscope":
        base_url = _endpoint("DASHSCOPE_BASE_URL", _DASHSCOPE_URL)
        return {
            "base_url": base_url,
            "api_key": clean_api_key(os.getenv("DASHSCOPE_API_KEY"))
            or (os.getenv("EMBEDDING_API_KEY", "") if _endpoint("EMBEDDING_BASE_URL") == base_url else ""),
        }
    if provider == "deepseek":
        return {
            "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
        }
    if provider == "claude":
        return {
            "base_url": _endpoint("CLAUDE_BASE_URL", _endpoint("LLM_BASE_URL")),
            "api_key": clean_api_key(os.getenv("CLAUDE_API_KEY")),
        }
    if provider == "gpt":
        return {
            "base_url": _endpoint("GPT_BASE_URL", _endpoint("LLM_BASE_URL")),
            "api_key": clean_api_key(os.getenv("GPT_API_KEY")),
        }
    if provider == "xiaomi":
        return {
            "base_url": os.environ.get("XIAOMI_BASE_URL", ""),
            "api_key": os.environ.get("XIAOMI_API_KEY", ""),
        }
    # fallback
    return {
        "base_url": os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"),
        "api_key": os.environ.get("LLM_API_KEY", ""),
    }


def get_llm_config(model_name: str) -> dict[str, str]:
    """
    根据模型名自动路由到对应供应商, 动态读取环境变量.

    不使用 lru_cache, 因为环境变量可能在运行时变化 (如 load_env).
    兼容未知模型: fallback 到默认 LLM_BASE_URL/LLM_API_KEY.
    """
    cfg = _get_provider_config(MODEL_TO_PROVIDER.get(model_name, ""))
    return {
        "base_url": cfg["base_url"].strip().rstrip("/"),
        "api_key": clean_api_key(cfg["api_key"]),
        "model": model_name,
    }


# ============================================================
# 向后兼容的模块级变量 (从环境变量读取, 仅用于其他模块直接引用)
# ============================================================

_yy = get_llm_config("yy_glm")
YY_BASE_URL = _yy["base_url"]
YY_API_KEY = _yy["api_key"]
P7_BASE_URL = _endpoint("P7_BASE_URL")
P7_API_KEY = clean_api_key(os.getenv("P7_API_KEY"))

LLM_BASE_URL = _endpoint("LLM_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = clean_api_key(os.getenv("LLM_API_KEY"))
if not LLM_API_KEY and LLM_BASE_URL == _endpoint("DEEPSEEK_BASE_URL", "https://api.deepseek.com"):
    LLM_API_KEY = clean_api_key(os.getenv("DEEPSEEK_API_KEY"))
if not LLM_API_KEY and LLM_BASE_URL == YY_BASE_URL:
    LLM_API_KEY = YY_API_KEY
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "deepseek-v4-pro")
LLM_MAX_ASYNC = 5
LLM_MAX_TOKEN_SIZE = 8192
LLM_REQUEST_INTERVAL = 0.5

# Embedding & Rerank 配置 (优先硅基流动, 动态读取环境变量)
SILICONFLOW_BASE_URL = _endpoint("SILICONFLOW_BASE_URL", _SILICONFLOW_URL)
SILICONFLOW_API_KEY = clean_api_key(os.getenv("SILICONFLOW_API_KEY"))

DASHSCOPE_BASE_URL = _endpoint("DASHSCOPE_BASE_URL", _DASHSCOPE_URL)
DASHSCOPE_API_KEY = clean_api_key(os.getenv("DASHSCOPE_API_KEY"))
DASHSCOPE_EMBEDDING_MODEL = "text-embedding-v3"

P7_EMBEDDING_MODEL = "p7_bge_m3"

EMBEDDING_DIM = 1024
EMBEDDING_MAX_TOKEN_SIZE = 8192
EMBEDDING_BATCH_NUM = 16
EMBEDDING_MAX_ASYNC = 8


def get_embedding_config() -> dict[str, str]:
    """A service-specific credential wins. Shared credentials follow their endpoint."""
    silicon_url = _endpoint("SILICONFLOW_BASE_URL", _SILICONFLOW_URL)
    dash_url = _endpoint("DASHSCOPE_BASE_URL", _DASHSCOPE_URL)
    silicon_key = clean_api_key(os.getenv("SILICONFLOW_API_KEY"))
    dash_key = clean_api_key(os.getenv("DASHSCOPE_API_KEY"))
    api_key = clean_api_key(os.getenv("EMBEDDING_API_KEY"))
    default_url = dash_url if dash_key and not (silicon_key or api_key) else silicon_url
    base_url = _endpoint("EMBEDDING_BASE_URL", default_url)
    use_dash = base_url == dash_url and (base_url != silicon_url or not silicon_key)
    if not api_key:
        if use_dash:
            api_key = dash_key
        elif base_url == silicon_url:
            api_key = silicon_key
    model = os.getenv("EMBEDDING_MODEL") or (DASHSCOPE_EMBEDDING_MODEL if use_dash else "BAAI/bge-m3")
    return {"api_key": api_key, "base_url": base_url, "model": model}


def get_rerank_config() -> dict[str, str]:
    """动态读取 Rerank 配置 (默认硅基流动 BAAI/bge-reranker-v2-m3)."""
    silicon_url = _endpoint("SILICONFLOW_BASE_URL", _SILICONFLOW_URL)
    base_url = _endpoint("RERANK_BASE_URL", silicon_url)
    api_key = clean_api_key(os.getenv("RERANK_API_KEY"))
    if not api_key and base_url == silicon_url:
        api_key = clean_api_key(os.getenv("SILICONFLOW_API_KEY"))
    model = os.getenv("RERANK_MODEL") or "BAAI/bge-reranker-v2-m3"
    return {"api_key": api_key, "base_url": base_url, "model": model}


# Compatibility snapshots for callers importing constants. Runtime clients use the getters above.
_embedding = get_embedding_config()
EMBEDDING_API_KEY = _embedding["api_key"]
EMBEDDING_BASE_URL = _embedding["base_url"]
EMBEDDING_MODEL = _embedding["model"]
_rerank = get_rerank_config()
RERANK_API_KEY = _rerank["api_key"]
RERANK_BASE_URL = _rerank["base_url"]
RERANK_MODEL = _rerank["model"]
