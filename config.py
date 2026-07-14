"""
Central configuration for Smart Study Buddy.
Reads secrets/settings from .env (see .env.example).
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ---- Paths -----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"          # raw uploaded notes, per subject
CHROMA_DIR = BASE_DIR / "chroma_db"   # persisted vector stores, per subject
FLASHCARD_DIR = BASE_DIR / "flashcards_store"

DATA_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)
FLASHCARD_DIR.mkdir(exist_ok=True)

# ---- Models ------------------------------------------------------------------
# Using Google Gemini (free tier) instead of OpenAI.
# Get a free key at https://aistudio.google.com/apikey
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-flash-latest")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")

# ---- Retrieval / grounding behaviour ------------------------------------------
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 5

# Similarity relevance threshold (0-1, higher = more relevant).
# Below this, we refuse to answer instead of calling the LLM at all.
# This is what guarantees "out-of-syllabus => refuse" even if the LLM
# would have been willing to guess.
RELEVANCE_THRESHOLD = 0.35

REFUSAL_MESSAGE = (
    "I don't have this in your notes{subject_clause}. "
    "This looks like it might be outside your uploaded material, "
    "so I won't guess — you may want to check your textbook or ask your instructor."
)
