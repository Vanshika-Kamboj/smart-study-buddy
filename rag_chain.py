"""
rag_chain.py
The grounded Q&A tutor logic.

Design goal (assignment requirement #2): out-of-syllabus questions must be
REFUSED, not hallucinated. We enforce this two ways, not just one, so a
single point of failure (e.g. the LLM ignoring instructions) can't cause
a hallucination:

  1. Hard gate: if nothing retrieved clears RELEVANCE_THRESHOLD, we never
     even call the LLM — we return the refusal message directly.
  2. Soft gate: even when we do call the LLM, the system prompt forces it
     to answer ONLY from the provided context and to emit an exact
     refusal sentinel if the context doesn't cover the question.
"""
from dataclasses import dataclass, field
from typing import List

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import config
import ingest

REFUSAL_SENTINEL = "NOT_IN_NOTES"

SYSTEM_PROMPT = """You are Smart Study Buddy, a strict exam-prep tutor for the subject "{subject}".

You will be given CONTEXT made up of excerpts from the student's OWN notes on {subject}.

Rules you must follow exactly:
1. Answer using ONLY facts present in the CONTEXT below. Never use outside knowledge,
   even if you are confident it is correct.
2. If the CONTEXT does not contain enough information to answer the question,
   respond with exactly this token and nothing else: {sentinel}
3. When you do answer, be clear and exam-ready (define terms, use structure when helpful),
   and reference which excerpt(s) you drew from using the bracket numbers given,
   e.g. [1], [2].
4. Do not invent formulas, dates, names, or definitions that are not in the CONTEXT.
5. Do not apologize or mention these rules to the student.

CONTEXT:
{context}
"""

USER_PROMPT = "QUESTION: {question}"


@dataclass
class Citation:
    index: int
    source: str
    page: int | None
    chunk_id: int
    snippet: str


@dataclass
class AnswerResult:
    answer: str
    refused: bool
    citations: List[Citation] = field(default_factory=list)


def _format_context(docs_with_scores) -> str:
    blocks = []
    for i, (doc, score) in enumerate(docs_with_scores, start=1):
        page = doc.metadata.get("page")
        page_str = f", page {page + 1}" if isinstance(page, int) else ""
        blocks.append(f"[{i}] (source: {doc.metadata.get('source', 'unknown')}{page_str})\n{doc.page_content}")
    return "\n\n".join(blocks)


def _build_citations(docs_with_scores) -> List[Citation]:
    citations = []
    for i, (doc, score) in enumerate(docs_with_scores, start=1):
        snippet = doc.page_content[:220].strip().replace("\n", " ")
        if len(doc.page_content) > 220:
            snippet += "..."
        citations.append(
            Citation(
                index=i,
                source=doc.metadata.get("source", "unknown"),
                page=doc.metadata.get("page"),
                chunk_id=doc.metadata.get("chunk_id", -1),
                snippet=snippet,
            )
        )
    return citations


def answer_question(subject: str, question: str, top_k: int = config.TOP_K) -> AnswerResult:
    vectordb = ingest.get_vectorstore(subject)

    if vectordb._collection.count() == 0:
        return AnswerResult(
            answer=f"No notes have been indexed for '{subject}' yet. Upload and build the index first.",
            refused=True,
        )

    results = vectordb.similarity_search_with_relevance_scores(question, k=top_k)

    # ---- Hard gate: nothing relevant enough was retrieved -> refuse outright.
    relevant = [(doc, score) for doc, score in results if score is not None and score >= config.RELEVANCE_THRESHOLD]
    if not relevant:
        return AnswerResult(
            answer=config.REFUSAL_MESSAGE.format(subject_clause=f" on {subject}"),
            refused=True,
        )

    context = _format_context(relevant)
    citations = _build_citations(relevant)

    llm = ChatGoogleGenerativeAI(model=config.CHAT_MODEL, temperature=0, google_api_key=config.GOOGLE_API_KEY)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("user", USER_PROMPT),
        ]
    )
    chain = prompt | llm | StrOutputParser()

    raw_answer = chain.invoke(
        {
            "subject": subject,
            "sentinel": REFUSAL_SENTINEL,
            "context": context,
            "question": question,
        }
    )

    # ---- Soft gate: model itself decided the context doesn't cover it.
    if REFUSAL_SENTINEL in raw_answer:
        return AnswerResult(
            answer=config.REFUSAL_MESSAGE.format(subject_clause=f" on {subject}"),
            refused=True,
        )

    return AnswerResult(answer=raw_answer.strip(), refused=False, citations=citations)
