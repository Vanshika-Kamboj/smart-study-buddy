"""
ingest.py
Handles loading a subject's raw notes (pdf/docx/txt), splitting them into
chunks, embedding them, and persisting them into a per-subject Chroma
collection so retrieval never mixes subjects together.
"""
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

import config


def _subject_raw_dir(subject: str) -> Path:
    d = config.DATA_DIR / subject / "raw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _subject_collection_dir(subject: str) -> Path:
    d = config.CHROMA_DIR / subject
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_uploaded_files(subject: str, uploaded_files) -> List[Path]:
    """Save Streamlit UploadedFile objects to disk under the subject's raw folder."""
    raw_dir = _subject_raw_dir(subject)
    saved_paths = []
    for f in uploaded_files:
        dest = raw_dir / f.name
        with open(dest, "wb") as out:
            out.write(f.getbuffer())
        saved_paths.append(dest)
    return saved_paths


def _load_single_file(path: Path) -> List[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix == ".docx":
        loader = Docx2txtLoader(str(path))
    elif suffix in (".txt", ".md"):
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use .pdf, .docx, .txt, or .md")

    docs = loader.load()
    # Normalize metadata: keep only filename (not full path) + page if present.
    for d in docs:
        d.metadata["source"] = path.name
        d.metadata.setdefault("page", None)
    return docs


def list_subjects() -> List[str]:
    if not config.DATA_DIR.exists():
        return []
    return sorted([p.name for p in config.DATA_DIR.iterdir() if p.is_dir()])


def list_subject_files(subject: str) -> List[str]:
    raw_dir = _subject_raw_dir(subject)
    return sorted([p.name for p in raw_dir.iterdir() if p.is_file()])


def build_or_update_index(subject: str) -> int:
    """
    (Re)builds the Chroma index for a subject from every file currently in
    data/<subject>/raw/. Returns the number of chunks indexed.
    Rebuilding from scratch each time keeps the demo simple and avoids
    duplicate-chunk bugs; for the notes volumes in a course this is fast.
    """
    raw_dir = _subject_raw_dir(subject)
    files = [p for p in raw_dir.iterdir() if p.is_file()]
    if not files:
        raise ValueError(f"No files found for subject '{subject}'. Upload notes first.")

    all_docs: List[Document] = []
    for path in files:
        all_docs.extend(_load_single_file(path))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)

    # Tag each chunk with a stable chunk id for citation display.
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i

    embeddings = GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL, google_api_key=config.GOOGLE_API_KEY)

    persist_dir = str(_subject_collection_dir(subject))
    # Fresh collection each rebuild so stale chunks never linger.
    vectordb = Chroma(
        collection_name=subject.replace(" ", "_"),
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    # Clear any existing vectors in this collection before re-adding.
    try:
        existing_ids = vectordb.get()["ids"]
        if existing_ids:
            vectordb.delete(ids=existing_ids)
    except Exception:
        pass

    vectordb.add_documents(chunks)
    return len(chunks)


def get_vectorstore(subject: str) -> Chroma:
    embeddings = GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL, google_api_key=config.GOOGLE_API_KEY)
    persist_dir = str(_subject_collection_dir(subject))
    return Chroma(
        collection_name=subject.replace(" ", "_"),
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )


def subject_has_index(subject: str) -> bool:
    try:
        vs = get_vectorstore(subject)
        return vs._collection.count() > 0
    except Exception:
        return False
