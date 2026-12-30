from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .database import Base, DATABASE_URL, SessionLocal, engine
from .rag_engine import active_generator_label, get_embedding_backend
from .routers import auth, documents, eval as eval_router, query
from .seed import seed_citerag


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_citerag(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Local Hybrid RAG Engine combining BM25, FAISS dense vectors, Reciprocal Rank Fusion, reranking, exact citations, and evaluation benchmarks.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", tags=["System"])
def health_check():
    return {
        "status": "ok",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "database": "sqlite" if DATABASE_URL.startswith("sqlite") else "postgresql",
        "embedding_backend": get_embedding_backend(),
        "generator_engine": active_generator_label(),
    }


app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(query.router)
app.include_router(eval_router.router)
