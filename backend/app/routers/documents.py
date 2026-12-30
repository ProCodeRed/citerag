from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from ..auth import get_current_user
from ..config import settings
from ..database import get_db
from ..models import Chunk, Document, User
from ..rag_engine import (
    chunk_pages,
    estimate_tokens,
    get_embedding_backend,
    invalidate_user_index,
    parse_document_pages,
)
from ..schemas import ChunkOut, DocumentOut

router = APIRouter(prefix="/api/documents", tags=["Documents"])


@router.get("", response_model=list[DocumentOut])
def list_documents(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return (
        db.query(Document)
        .filter(Document.user_id == current_user.id)
        .order_by(Document.created_at.desc())
        .all()
    )


@router.get("/{doc_id}/chunks", response_model=list[ChunkOut])
def list_document_chunks(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    doc = db.query(Document).filter(Document.id == doc_id, Document.user_id == current_user.id).first()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return (
        db.query(Chunk)
        .filter(Chunk.document_id == doc.id)
        .order_by(Chunk.chunk_index.asc())
        .all()
    )


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    title: str = Form(""),
    chunk_size: int = Form(520),
    chunk_overlap: int = Form(80),
    strategy: str = Form("recursive"),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    fname = (file.filename or "document.txt").strip()
    if not fname.lower().endswith((".pdf", ".md", ".txt", ".py", ".ts", ".tsx", ".js")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Supported formats: PDF, Markdown (.md), Text (.txt), Python (.py), TypeScript (.ts/.tsx), JavaScript (.js).",
        )

    chunk_size = max(180, min(chunk_size, 2000))
    chunk_overlap = max(0, min(chunk_overlap, chunk_size // 2))
    strategy = "sentence" if strategy == "sentence" else "recursive"

    raw = await file.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="File exceeds 15 MB limit.")

    try:
        doc_type, pages = parse_document_pages(fname, raw)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap, strategy=strategy)
    if not chunks:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No text chunks could be created from file.")

    backend = get_embedding_backend()
    doc = Document(
        user_id=current_user.id,
        title=title.strip() or Path(fname).stem.replace("-", " ").replace("_", " ").title(),
        filename=fname,
        doc_type=doc_type,
        page_count=len(pages),
        chunk_count=len(chunks),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=strategy,
        char_count=sum(len(t) for _, t in pages),
        embedding_backend=backend,
    )
    db.add(doc)
    db.flush()

    for idx, (page_num, content) in enumerate(chunks):
        db.add(
            Chunk(
                document_id=doc.id,
                user_id=current_user.id,
                chunk_index=idx,
                page_number=page_num,
                content=content,
                token_count=estimate_tokens(content),
            )
        )
    db.commit()
    db.refresh(doc)
    invalidate_user_index(current_user.id)
    return doc


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    doc_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    doc = db.query(Document).filter(Document.id == doc_id, Document.user_id == current_user.id).first()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    db.delete(doc)
    db.commit()
    invalidate_user_index(current_user.id)
