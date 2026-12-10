"""Local HTTP interface for the retrieval workbench."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from finrolerag.config.paths import PROJECT_ROOT, load_env
from finrolerag.config.subject_settings import SubjectEnvironment, is_loopback

from .engine import run
from .retrieval import Library, capabilities
from .sources import UnknownSourceDocument

STATIC = Path(__file__).with_name("static")
EXAMPLES = [
    {
        "title": "浪莎股份 · 股权质押",
        "corpus": "filings",
        "question": "浪莎股份在2018年10月11日披露的公告中，质权银行是哪家，涉及多少股？",
    },
    {
        "title": "中电兴发 · 股份回购",
        "corpus": "filings",
        "question": "中电兴发2018年9月18日的回购公告中，回购股数和支付总金额是多少？",
    },
    {
        "title": "晶科能源 · 担保进展",
        "corpus": "guarantees",
        "question": "晶科能源2024年6月22日披露的担保进展公告中，为玉环晶科提供的那笔担保，债权人是谁？担保金额是多少？",
    },
    {
        "title": "美年健康 · 担保债权人",
        "corpus": "guarantees",
        "question": "美年健康2024年6月15日披露的担保进展公告中，为美年大健康提供的那笔担保，债权人是谁？担保金额是多少？",
    },
    {
        "title": "委托贷款 · 三方关系",
        "corpus": "contracts",
        "question": "丁公司委托中行银行向庚公司发放贷款，条款如何描述三方的委托关系？",
    },
]


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    corpus: Literal["auto", "filings", "contracts", "guarantees"] = "auto"
    mode: Literal["local", "online"] = "local"
    previous: str = Field(default="", max_length=1600)
    document: str = Field(default="", max_length=180)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value):
        if not value.strip():
            raise ValueError("请输入问题")
        return value.strip()


class SubjectForm(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool
    base_url: str = Field(max_length=2048)
    model: str = Field(min_length=1, max_length=200)
    api_key: SecretStr | None = None


def local_settings_access(request):
    origin = request.headers.get("origin")
    if (not request.client or not is_loopback(request.client.host) or not is_loopback(request.url.hostname)
            or (origin and origin != f"{request.url.scheme}://{request.url.netloc}")):
        raise HTTPException(403, "请在运行服务的本机打开工作台设置。")


def create_app(data_dir: Path | None = None, cache_dir: Path | None = None, *, env_file: Path | None = None):
    @asynccontextmanager
    async def lifespan(app):
        data = data_dir or (
            Path.cwd() / "data"
            if (Path.cwd() / "data/real_finann_bench/chunks.json").is_file()
            else PROJECT_ROOT / "data"
        )
        env = env_file or data.parent / ".env"
        app.state.subject_env = SubjectEnvironment(env)
        load_env(env)
        app.state.library = Library(data, cache_dir or data.parent / "results/runs/workbench")
        yield

    app = FastAPI(title="FinRoleRAG 工作台", lifespan=lifespan)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/settings")
    def settings_page():
        return FileResponse(STATIC / "settings.html")

    @app.get("/api/settings/subjects")
    def read_settings(request: Request):
        local_settings_access(request)
        return JSONResponse(app.state.subject_env.sync().public(), headers={"Cache-Control": "no-store"})

    @app.put("/api/settings/subjects")
    async def update_settings(request: Request):
        local_settings_access(request)
        try:
            form = SubjectForm.model_validate(await request.json())
            saved = app.state.subject_env.save(enabled=form.enabled, base_url=form.base_url, model=form.model,
                                               api_key=form.api_key.get_secret_value() if form.api_key is not None else None)
        except ValueError:
            # A validation error may contain the submitted key. Send only a fixed message.
            raise HTTPException(422, "请检查接口地址、模型 ID 和密钥格式。") from None
        except OSError:
            raise HTTPException(503, "无法写入本地 .env，请检查目录权限。") from None
        return JSONResponse(saved.public(), headers={"Cache-Control": "no-store"})

    def workspace_models():
        app.state.subject_env.sync()
        models = capabilities()
        if "guarantees" not in app.state.library.books:
            models.pop("subject", None)
        return models

    @app.get("/api/workspace")
    def workspace():
        books = app.state.library.books
        return {
            "corpora": {
                name: {"chunks": len(b.rows), "documents": len(b.docs)} for name, b in books.items()
            },
            "models": workspace_models(),
            "examples": [e for e in EXAMPLES if e["corpus"] in books],
        }

    def lookup(corpus: str, chunk_id: str):
        book = app.state.library.books.get(corpus)
        if not book or chunk_id not in book.by_id:
            raise HTTPException(404, "未找到该证据段")
        return book

    @app.get("/sources/{corpus}/{chunk_id}")
    def source_page(corpus: str, chunk_id: str):
        lookup(corpus, chunk_id)
        return FileResponse(STATIC / "source.html")

    @app.get("/api/sources/{corpus}/{chunk_id}")
    def source(corpus: str, chunk_id: str, document: str | None = None):
        book = lookup(corpus, chunk_id)
        try:
            return book.document(chunk_id, document)
        except UnknownSourceDocument as exc:
            raise HTTPException(404, "未找到与片段匹配的来源文件") from exc

    @app.post("/api/query")
    async def query(payload: Query):
        if payload.mode == "online" and not any(workspace_models().values()):
            raise HTTPException(409, "尚未配置模型服务，可使用本地检索。")

        async def stream():
            try:
                async for event in run(app.state.library, **payload.model_dump()):
                    yield json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
            except Exception:
                logging.getLogger(__name__).exception("Workbench query failed")
                yield (
                    json.dumps(
                        {"type": "error", "message": "本次检索未完成。请重试，或切换为本地模式。"},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        return StreamingResponse(
            stream(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")
    return app
