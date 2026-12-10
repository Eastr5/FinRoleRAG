"""
LLM 调用包装器 — 非流式请求 + 自动供应商路由.

- 默认使用 OpenAI 兼容 `v1/chat/completions` 非流式接口
- 不传 max_tokens (undefined) - 让模型自主决定
- 根据模型名自动路由到对应供应商 (YY / P7)
- 支持同供应商内回退

注: 本模块 import 时无 IO 副作用. 如需加载 .env, 请先调用
`finrolerag.config.paths.load_env()`.
"""

from __future__ import annotations

import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from requests import HTTPError

from finrolerag.config.llm import (
    MODEL_TO_PROVIDER,
    YY_CHAT_MODELS,
    clean_api_key,
    get_llm_config,
    get_model_extra_params,
    is_no_auth_endpoint,
    supports_temperature,
)
from finrolerag.llm.rpm_limiter import acquire_rpm_slot

# 共享线程池: 默认 run_in_executor(None) 仅 ~32 线程, 对 I/O 密集的 LLM 调用是瓶颈.
# 开大到 256 (或 LLM_EXECUTOR_WORKERS), 让高并发评测的真实 HTTP 并行不被线程池卡住.
# RPM 限速器仍独立生效 (小米等), 不受影响.
_EXECUTOR_WORKERS = int(os.environ.get("LLM_EXECUTOR_WORKERS", "256"))
_LLM_EXECUTOR = ThreadPoolExecutor(max_workers=_EXECUTOR_WORKERS, thread_name_prefix="llm")

# 同供应商内的回退顺序 (qwen35 放最后, 因为它容易卡住)
_FALLBACK_ORDER: dict[str, list[str]] = {
    "yy": list(YY_CHAT_MODELS.keys()),
    "p7": ["p7_glm51", "p7_gemma4", "p7_qwen35"],
    "xiaomi": ["mimo-v2.5-pro"],    # 单模型, 无同供应商回退
    "claude": [],                   # 不跨模型回退, 避免混入其他模型的答案
    "gpt": [],
}


def _is_missing_api_key(api_key: str | None, base_url: str = "") -> bool:
    """判断 API Key 是否缺失. 对于本机或环境变量声明的免鉴权网关, 不视为缺失."""
    return not clean_api_key(api_key) and not is_no_auth_endpoint(base_url)


def _request_timeout() -> float:
    """工作台启动时才加载 .env，因此在发送请求时读取秒数。"""
    return float(os.environ.get("LLM_TIMEOUT", "").strip() or "60")


async def call_llm_completion(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float = 0.2,
    response_format: dict | None = None,
    *,
    allow_redirects: bool = True,
) -> str:
    """
    非流式调用 OpenAI 兼容 `v1/chat/completions`.

    使用 requests (同步) + asyncio.to_thread, 避免 httpx 在某些环境下卡死.
    """
    import requests as _requests

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if key := clean_api_key(api_key):
        headers["Authorization"] = f"Bearer {key}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    if supports_temperature(model):
        payload["temperature"] = temperature
    payload.update(get_model_extra_params(model))  # 供应商特定参数 (如 MiMo 关闭推理)
    if response_format is not None:
        payload["response_format"] = response_format

    url = f"{base_url.rstrip('/')}/chat/completions"

    # RPM 限速: 预约时间槽, sleep 到时刻后发请求 (RPM=0 时 no-op)
    await acquire_rpm_slot(model)

    def _sync_call() -> str:
        resp = _requests.post(url, headers=headers, json=payload, timeout=_request_timeout(),
                              allow_redirects=allow_redirects)
        resp.raise_for_status()
        if not allow_redirects and resp.is_redirect:
            raise ValueError("The configured endpoint redirected the request")
        data = resp.json()
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return ""
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            return "".join(block["text"] for block in content if isinstance(block, dict)
                           and block.get("type") == "text" and isinstance(block.get("text"), str))
        return content if isinstance(content, str) else ""

    return await asyncio.get_running_loop().run_in_executor(_LLM_EXECUTOR, _sync_call)


async def call_llm_stream(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float = 0.2,
    response_format: dict | None = None,
) -> str:
    """
    流式调用 - 使用 requests + asyncio.to_thread, 避免 httpx 卡死.
    """
    import requests as _requests

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if key := clean_api_key(api_key):
        headers["Authorization"] = f"Bearer {key}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
    }
    if supports_temperature(model):
        payload["temperature"] = temperature
    payload.update(get_model_extra_params(model))  # 供应商特定参数 (如 MiMo 关闭推理)
    if response_format is not None:
        payload["response_format"] = response_format

    # RPM 限速: 预约时间槽, sleep 到时刻后发请求 (RPM=0 时 no-op)
    await acquire_rpm_slot(model)

    def _sync_stream() -> str:
        full_content = ""
        with _requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
            timeout=_request_timeout(),
            stream=True,
        ) as resp:
            resp.raise_for_status()
            resp.encoding = "utf-8"  # SSE 响应常不带 charset, requests 会按 ISO-8859-1 解码导致中文块解析失败被跳过
            for line in resp.iter_lines(decode_unicode=True):
                line = line.strip() if line else ""
                if not line:
                    continue
                if line.startswith("data: "):
                    line = line[6:]
                if line == "[DONE]":
                    break
                try:
                    chunk = json.loads(line)
                    # 末尾的 usage 块 choices 为空列表
                    delta = (chunk.get("choices") or [{}])[0].get("delta", {})
                    if "content" in delta and delta["content"]:
                        full_content += delta["content"]
                except json.JSONDecodeError:
                    continue
        return full_content

    return await asyncio.get_running_loop().run_in_executor(_LLM_EXECUTOR, _sync_stream)


async def call_llm_with_retry(
    prompt: str,
    temperature: float = 0.2,
    max_retries: int = 5,
    retry_delay: float = 1.0,
    use_p7: bool | None = None,  # 已废弃, 由 preferred_model 自动决定
    preferred_model: str = "yy_glm",
    allow_fallback: bool = True,
    response_format: dict | None = None,
) -> str:
    """
    带重试机制的 LLM 调用 - 根据模型名自动路由到供应商.

    关键设计:
    - 根据模型名前缀自动选择供应商 (yy_* -> YY, p7_* -> P7)
    - 默认使用非流式 OpenAI 兼容 completion
    - 不传 max_tokens (undefined), 让模型自主决定
    - 同供应商内失败后回退到该供应商的其他模型
    """
    last_error: Exception | None = None

    provider = MODEL_TO_PROVIDER.get(preferred_model, "")
    fallback_models = _FALLBACK_ORDER.get(provider, []) if allow_fallback else []
    models_to_try = [preferred_model] + [m for m in fallback_models if m != preferred_model]

    for model_name in models_to_try:
        cfg = get_llm_config(model_name)
        model_base_url = cfg["base_url"]
        model_api_key = cfg["api_key"]

        if not model_base_url:
            last_error = RuntimeError(f"Missing endpoint for model '{model_name}'")
            continue
        if _is_missing_api_key(model_api_key, model_base_url):
            last_error = RuntimeError(f"Missing API key for model '{model_name}'")
            print(f"    [WARN] {model_name} skipped: missing API key")
            continue

        for attempt in range(max_retries):
            try:
                # LLM_STREAM=1: 流式接收. 部分中转网关约 2 分钟断开非流式请求, 长输出 (如整表抽取) 需流式.
                call = call_llm_stream if os.environ.get("LLM_STREAM", "") == "1" else call_llm_completion
                content = await call(
                    model_base_url, model_api_key, model_name,
                    prompt, temperature, **({"response_format": response_format} if response_format is not None else {}),
                )
                if content and content.strip():
                    return content
                print(f"    [WARN] {model_name} empty response, retry...")
                await asyncio.sleep(retry_delay)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                status = exc.response.status_code if isinstance(exc, HTTPError) and exc.response is not None else None
                if status in (401, 402, 403):
                    raise RuntimeError(f"LLM request rejected for {model_name} (HTTP {status})") from exc
                if status is not None and 400 <= status < 500 and status not in (408, 409, 425, 429):
                    break
                # 429 Rate Limit: 额外退避 10s, 避免重试风暴
                is_rate_limited = status == 429 or (status is None and "429" in str(exc))
                wait = retry_delay * (2 ** attempt)
                if is_rate_limited:
                    wait += 10.0
                if attempt < max_retries - 1:
                    tag = "429-RATE-LIMIT" if is_rate_limited else "RETRY"
                    print(f"    [{tag}] {model_name} {type(exc).__name__}: {str(exc)[:100]}")
                    await asyncio.sleep(wait)
        print(f"    [WARN] {model_name} exhausted, trying next model...")

    raise RuntimeError(f"All LLM models failed. Last error: {last_error}")


if __name__ == "__main__":  # pragma: no cover
    import sys

    async def test() -> None:
        from finrolerag.config.llm import ALL_CHAT_MODELS
        from finrolerag.config.paths import load_env

        load_env()

        print("=" * 60)
        print("Testing LLM (auto provider routing)")
        print("=" * 60)

        test_prompt = "用一句话回答:什么是担保?"

        for model_name in ALL_CHAT_MODELS:
            print(f"\n--- {model_name} ({ALL_CHAT_MODELS[model_name]}) ---")
            try:
                result = await call_llm_with_retry(test_prompt, preferred_model=model_name)
                print(f"Result: {result[:100]}...")
            except Exception as exc:  # noqa: BLE001
                print(f"FAILED: {exc}")

    asyncio.run(test())
    sys.exit(0)
