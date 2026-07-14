"""
flashcards.py
Requirement #3: turn retrieved notes content into spaced-repetition flashcards.

Two responsibilities:
  1. Generation: pull relevant chunks for a topic and ask the LLM to produce
     Q/A flashcards grounded ONLY in that context (same anti-hallucination
     discipline as rag_chain.py).
  2. Scheduling: a standard SM-2 algorithm (the algorithm behind Anki/SuperMemo)
     tracks each card's ease factor, interval, and next-due date, persisted
     to a small JSON file per subject.
"""
import json
import uuid
from dataclasses import dataclass, asdict, field
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

import config
import ingest

GENERATION_SYSTEM_PROMPT = """You are a flashcard writer for a student studying "{subject}".

You will receive CONTEXT excerpts from the student's own notes about the topic "{topic}".
Create exactly {n} exam-style flashcards using ONLY information present in the CONTEXT.
Do not invent any fact, number, or definition that is not in the CONTEXT.
If the CONTEXT is too thin to make {n} good, distinct flashcards, make fewer instead of
padding with invented content.

Return ONLY valid JSON (no markdown fences, no commentary) in this exact shape:
{{"cards": [{{"front": "question text", "back": "concise answer text"}}, ...]}}

CONTEXT:
{context}
"""


@dataclass
class Flashcard:
    id: str
    subject: str
    topic: str
    front: str
    back: str
    source: str
    # SM-2 scheduling state
    ease_factor: float = 2.5
    interval_days: int = 0
    repetitions: int = 0
    due_date: str = field(default_factory=lambda: date.today().isoformat())


def _store_path(subject: str) -> Path:
    return config.FLASHCARD_DIR / f"{subject}.json"


def _load_all(subject: str) -> List[Flashcard]:
    path = _store_path(subject)
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Flashcard(**c) for c in raw]


def _save_all(subject: str, cards: List[Flashcard]) -> None:
    path = _store_path(subject)
    path.write_text(json.dumps([asdict(c) for c in cards], indent=2), encoding="utf-8")


def generate_flashcards(subject: str, topic: str, n: int = 5, top_k: int = 6) -> List[Flashcard]:
    """Retrieve context for `topic` and ask the LLM to write grounded flashcards."""
    vectordb = ingest.get_vectorstore(subject)
    if vectordb._collection.count() == 0:
        raise ValueError(f"No notes indexed for '{subject}' yet.")

    results = vectordb.similarity_search_with_relevance_scores(topic, k=top_k)
    relevant = [(doc, score) for doc, score in results if score is not None and score >= config.RELEVANCE_THRESHOLD]

    if not relevant:
        raise ValueError(
            f"'{topic}' doesn't seem to be covered in your {subject} notes, "
            "so I won't generate flashcards from outside material."
        )

    context_blocks = []
    sources = set()
    for doc, _ in relevant:
        context_blocks.append(doc.page_content)
        sources.add(doc.metadata.get("source", "unknown"))
    context = "\n\n---\n\n".join(context_blocks)

    llm = ChatGoogleGenerativeAI(model=config.CHAT_MODEL, temperature=0.3, google_api_key=config.GOOGLE_API_KEY)
    prompt = ChatPromptTemplate.from_messages([("system", GENERATION_SYSTEM_PROMPT)])
    parser = JsonOutputParser()
    chain = prompt | llm | parser

    result = chain.invoke({"subject": subject, "topic": topic, "n": n, "context": context})
    raw_cards = result.get("cards", [])

    source_label = ", ".join(sorted(sources))
    new_cards = [
        Flashcard(
            id=str(uuid.uuid4()),
            subject=subject,
            topic=topic,
            front=c["front"],
            back=c["back"],
            source=source_label,
        )
        for c in raw_cards
    ]

    existing = _load_all(subject)
    existing.extend(new_cards)
    _save_all(subject, existing)
    return new_cards


def get_due_cards(subject: str, on_date: Optional[date] = None) -> List[Flashcard]:
    on_date = on_date or date.today()
    return [c for c in _load_all(subject) if date.fromisoformat(c.due_date) <= on_date]


def get_all_cards(subject: str) -> List[Flashcard]:
    return _load_all(subject)


def review_card(subject: str, card_id: str, quality: int) -> Flashcard:
    """
    SM-2 update. `quality` is 0-5 (student's self-rated recall):
      0-2 = failed / hard reset, 3 = correct but hard, 4 = correct with hesitation,
      5 = perfect recall.
    """
    cards = _load_all(subject)
    idx = next((i for i, c in enumerate(cards) if c.id == card_id), None)
    if idx is None:
        raise ValueError("Card not found")

    card = cards[idx]

    if quality < 3:
        card.repetitions = 0
        card.interval_days = 1
    else:
        if card.repetitions == 0:
            card.interval_days = 1
        elif card.repetitions == 1:
            card.interval_days = 6
        else:
            card.interval_days = round(card.interval_days * card.ease_factor)
        card.repetitions += 1

    card.ease_factor = max(
        1.3,
        card.ease_factor + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02)),
    )
    card.due_date = (date.today() + timedelta(days=card.interval_days)).isoformat()

    cards[idx] = card
    _save_all(subject, cards)
    return card


def delete_all_cards(subject: str) -> None:
    _save_all(subject, [])
