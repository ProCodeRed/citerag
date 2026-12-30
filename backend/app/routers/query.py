import json
from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from ..auth import get_current_user
from ..config import settings
from ..database import get_db
from ..models import Chunk, Document, EvalCase, EvalRun, QueryLog, User
from ..rag_engine import (
    active_generator_label,
    generate_grounded_answer,
    get_embedding_backend,
    retrieve,
)
from ..schemas import (
    CitationChunk,
    EvalRunOut,
    ModeBenchmarkMetric,
    OverviewOut,
    QueryHistoryItem,
    QueryRequest,
    QueryResponseOut,
)

router = APIRouter(prefix="/api", tags=["Hybrid RAG Query"])


def _serialize_eval_run(run: EvalRun) -> EvalRunOut:
    raw = json.loads(run.results_json) if run.results_json else []
    return EvalRunOut(
        id=run.id,
        top_k=run.top_k,
        num_cases=run.num_cases,
        embedding_backend=run.embedding_backend,
        results=[ModeBenchmarkMetric(**m) for m in raw],
        created_at=run.created_at,
    )


@router.get("/overview", response_model=OverviewOut)
def get_overview(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    docs = (
        db.query(Document)
        .filter(Document.user_id == current_user.id)
        .order_by(Document.created_at.desc())
        .all()
    )
    chunks_count = db.query(Chunk).filter(Chunk.user_id == current_user.id).count()
    queries_count = db.query(QueryLog).filter(QueryLog.user_id == current_user.id).count()
    eval_cases_count = db.query(EvalCase).filter(EvalCase.user_id == current_user.id).count()
    latest = (
        db.query(EvalRun)
        .filter(EvalRun.user_id == current_user.id)
        .order_by(EvalRun.created_at.desc(), EvalRun.id.desc())
        .first()
    )
    backend = get_embedding_backend()
    return OverviewOut(
        documents_count=len(docs),
        chunks_count=chunks_count,
        queries_count=queries_count,
        eval_cases_count=eval_cases_count,
        embedding_backend=backend,
        embedding_model=settings.FASTEMBED_MODEL if backend == "fastembed" else "tfidf-bigram-l2",
        generator_engine=active_generator_label(),
        latest_eval=_serialize_eval_run(latest) if latest else None,
        documents=docs,
    )


@router.post("/query", response_model=QueryResponseOut)
async def ask_rag(
    payload: QueryRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    citations, latency_ms, backend = retrieve(
        db,
        current_user.id,
        payload.question,
        mode=payload.mode,
        top_k=payload.top_k,
        rrf_alpha=payload.rrf_alpha,
        doc_ids=payload.doc_ids,
    )
    answer, gen_engine, faithfulness = await generate_grounded_answer(payload.question, citations)

    log = QueryLog(
        user_id=current_user.id,
        question=payload.question.strip(),
        mode=payload.mode,
        answer=answer,
        citations_json=json.dumps([c.model_dump() for c in citations]),
        faithfulness=faithfulness,
        latency_ms=latency_ms,
        generator_engine=gen_engine,
    )
    db.add(log)
    db.commit()
    db.refresh(log)

    return QueryResponseOut(
        id=log.id,
        question=log.question,
        mode=payload.mode,
        answer=answer,
        citations=citations,
        faithfulness_score=faithfulness,
        latency_ms=latency_ms,
        embedding_backend=backend,
        generator_engine=gen_engine,
        created_at=log.created_at,
    )


@router.get("/query/history", response_model=list[QueryHistoryItem])
def get_query_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    logs = (
        db.query(QueryLog)
        .filter(QueryLog.user_id == current_user.id)
        .order_by(QueryLog.created_at.desc(), QueryLog.id.desc())
        .limit(20)
        .all()
    )
    out: list[QueryHistoryItem] = []
    for l in logs:
        cites_raw = json.loads(l.citations_json) if l.citations_json else []
        out.append(
            QueryHistoryItem(
                id=l.id,
                question=l.question,
                mode=l.mode,
                answer=l.answer,
                faithfulness=l.faithfulness,
                latency_ms=l.latency_ms,
                generator_engine=l.generator_engine,
                citations=[CitationChunk(**c) for c in cites_raw],
                created_at=l.created_at,
            )
        )
    return out


@router.delete("/query/history", status_code=status.HTTP_204_NO_CONTENT)
def clear_query_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    db.query(QueryLog).filter(QueryLog.user_id == current_user.id).delete()
    db.commit()
