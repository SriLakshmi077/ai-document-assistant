"""
FastAPI Application Entry Point.
Configures CORS middleware, lifespan events, routes, and OpenAPI metadata.
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from rag_backend.config import settings
from rag_backend.api.routes import router as api_router, vector_store, embedding_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    print(f"🚀 Initializing {settings.PROJECT_NAME} v{settings.VERSION}...")
    print(f"📁 Storage directory: {settings.DATA_DIR}")
    print(f"🧠 Embedding Provider: {embedding_engine.provider}")
    print(f"🤖 LLM Provider: {settings.LLM_PROVIDER}")
    yield
    print("🛑 Shutting down AI Document Assistant...")


app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "Production-grade **Retrieval-Augmented Generation (RAG) Document & Knowledge Assistant**.\n\n"
        "### Features:\n"
        "- 📄 **Multi-Format Ingestion**: PDF, DOCX, TXT, MD, CSV, JSON\n"
        "- ✂️ **Recursive Text Chunking**: Semantic boundaries with configurable overlap\n"
        "- 🔍 **Vector Search**: Fast cosine similarity retrieval\n"
        "- 🤖 **Grounded Generation**: Gemini, OpenAI, or local offline fallback\n"
        "- 📌 **Exact Citations**: Page numbers, snippets, and similarity scores\n"
        "- 🛡️ **Hallucination Guardrails**: Refusal and confidence filtering for unsupported questions\n"
    ),
    version=settings.VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.API_V1_PREFIX)


@app.get("/", tags=["System"])
async def root():
    """Root endpoint with quick service info and links."""
    return {
        "project": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "online",
        "docs_url": "/docs",
        "health_check": f"{settings.API_V1_PREFIX}/health"
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all global exception handler."""
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalServerError",
            "detail": str(exc),
            "path": request.url.path
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("rag_backend.main:app", host=settings.HOST, port=settings.PORT, reload=True)
