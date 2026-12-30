import json
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..auth import get_current_user
from ..database import get_db
from ..models import EvalCase, EvalRun, User
from ..rag_engine import run_eval_benchmark
from ..schemas import EvalCaseCreate, EvalCaseOut, EvalRunOut, EvalRunRequest, ModeBenchmarkMetric

router = APIRouter(prefix="/api/eval", tags=["Evaluation Harness"])


def _serialize_run(run: EvalRun) -> EvalRunOut:
    raw = json.loads(run.results_json) if run.results_json else []
    return EvalRunOut(
        id=run.id,
        top_k=run.top_k,
        num_cases=run.num_cases,
        embedding_backend=run.embedding_backend,
        results=[ModeBenchmarkMetric(**m) for m in raw],
        created_at=run.created_at,
    )


@router.get("/cases", response_model=list[EvalCaseOut])
def list_cases(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    return (
        db.query(EvalCase)
        .filter(EvalCase.user_id == current_user.id)
        .order_by(EvalCase.created_at.desc())
        .all()
    )


@router.post("/cases", response_model=EvalCaseOut, status_code=status.HTTP_201_CREATED)
def create_case(
    payload: EvalCaseCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = EvalCase(
        user_id=current_user.id,
        question=payload.question.strip(),
        expected_doc_title=payload.expected_doc_title.strip(),
        expected_keywords=payload.expected_keywords.strip(),
        reference_answer=payload.reference_answer.strip(),
    )
    db.add(case)
    db.commit()
    db.refresh(case)
    return case


@router.delete("/cases/{case_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_case(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = db.query(EvalCase).filter(EvalCase.id == case_id, EvalCase.user_id == current_user.id).first()
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Eval case not found.")
    db.delete(case)
    db.commit()


@router.post("/run", response_model=EvalRunOut)
def execute_eval(
    payload: EvalRunRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    cases = db.query(EvalCase).filter(EvalCase.user_id == current_user.id).all()
    if not cases:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Add at least one evaluation question before running benchmarks.",
        )
    metrics, backend = run_eval_benchmark(
        db, current_user.id, cases, top_k=payload.top_k, rrf_alpha=payload.rrf_alpha
    )
    run = EvalRun(
        user_id=current_user.id,
        top_k=payload.top_k,
        num_cases=len(cases),
        embedding_backend=backend,
        results_json=json.dumps([m.model_dump() for m in metrics]),
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return _serialize_run(run)


@router.get("/runs", response_model=list[EvalRunOut])
def list_runs(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    runs = (
        db.query(EvalRun)
        .filter(EvalRun.user_id == current_user.id)
        .order_by(EvalRun.created_at.desc(), EvalRun.id.desc())
        .limit(15)
        .all()
    )
    return [_serialize_run(r) for r in runs]
