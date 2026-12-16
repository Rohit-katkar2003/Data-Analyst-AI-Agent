from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.v1.router import api_router
from core.config import BASE_DIR, settings
from core.observability import init_observability, langfuse_status

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_observability()
    logger.info(
        "Starting %s v%s | provider=%s model=%s | langfuse=%s | mcp=%s",
        settings.PROJECT_NAME,
        settings.VERSION,
        settings.resolved_provider,
        settings.active_model,
        settings.langfuse_configured,
        settings.MCP_ENABLED,
    )
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "AI data analyst with a tool-using LangGraph agent, MCP data tools, "
        "Langfuse observability and an evaluation harness."
    ),
    version=settings.VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.API_V1_STR)

STATIC_DIR = BASE_DIR / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {
        "message": f"Welcome to {settings.PROJECT_NAME}",
        "docs": "/docs",
        "note": "static/index.html not found",
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "version": settings.VERSION,
        "provider": settings.resolved_provider,
        "model": settings.active_model,
        "llm_configured": settings.llm_configured,
        "langfuse": langfuse_status(),
        "mcp_enabled": settings.MCP_ENABLED,
    }
