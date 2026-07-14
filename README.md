# Smart Study Buddy: Notes Q&A

A grounded retrieval tutor over **your own** subject notes. Ask exam-style
questions and get answers with citations to your actual files — and get
refused (not hallucinated to) when you ask something outside your uploaded
material. Includes a flashcard generator with SM-2 spaced repetition.

**Stack:** LangChain · ChromaDB · Streamlit · Google Gemini (free tier)

---

## 1. Project goals (mapped to this code)

| Goal | Where it lives |
|---|---|
| 1. Grounded Q&A tutor, deployed | `app.py` (Streamlit UI), `rag_chain.py` (grounded answering) |
| 2. Refuse out-of-syllabus questions instead of hallucinating | `rag_chain.py` — relevance-threshold gate + strict system prompt with refusal sentinel |
| 3. Flashcard generator from retrieved content, spaced repetition | `flashcards.py` — LLM-grounded card generation + SM-2 scheduler |

---

## 2. Setup in VS Code

### Prerequisites
- Python 3.10+ installed
- A free Google Gemini API key ([aistudio.google.com/apikey](https://aistudio.google.com/apikey))
- VS Code with the **Python extension** (ms-python.python)

### Steps

1. **Open the folder in VS Code**
   ```
   code smart_study_buddy
   ```

2. **Create and activate a virtual environment** (open a VS Code terminal:
   `` Ctrl+` `` / `` Cmd+` ``)
   ```bash
   python3 -m venv venv

   # macOS / Linux
   source venv/bin/activate

   # Windows (PowerShell)
   venv\Scripts\Activate.ps1
   ```
   In VS Code, when prompted "Select Interpreter", choose the one inside
   `./venv`. (Or: `Ctrl+Shift+P` → "Python: Select Interpreter" → pick `venv`.)

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Add your API key**
   ```bash
   cp .env.example .env
   ```
   Open `.env` in VS Code and paste your key:
   ```
   GOOGLE_API_KEY=AIza...
   ```

5. **Run the app**
   ```bash
   streamlit run app.py
   ```
   VS Code will open a terminal showing a local URL (usually
   `http://localhost:8501`) — it should also open in your browser
   automatically. Keep the terminal running while you use the app.

---

## 3. Using the app

1. **Sidebar → Subject**: type a new subject name (e.g. "Organic Chemistry")
   or pick an existing one.
2. **Upload notes**: PDF, DOCX, TXT, or MD files. Click **Save uploaded
   files**.
3. Click **🔨 Build / rebuild index** — this chunks your notes and embeds
   them into a per-subject ChromaDB collection stored in `chroma_db/`.
4. **💬 Ask a Question tab**: ask anything. Answers show a **Sources**
   expander citing the exact file (and page, for PDFs) used. Ask something
   unrelated to your notes and you'll get a clear refusal instead of a
   made-up answer.
5. **🗂️ Flashcards tab**:
   - Enter a topic that's covered in your notes and generate N flashcards.
   - Review due cards on the right; rate your recall (Again / Hard / Good /
     Easy) and the SM-2 scheduler decides when you'll see each card again.

Each subject's notes, vector index, and flashcards are kept separate, so you
can study multiple courses without them mixing.

---

## 4. Project structure

```
smart_study_buddy/
├── app.py                # Streamlit UI (entry point)
├── config.py              # paths, model names, thresholds
├── ingest.py               # load/chunk/embed notes -> Chroma per subject
├── rag_chain.py            # grounded Q&A + refusal + citations
├── flashcards.py            # grounded flashcard generation + SM-2 scheduler
├── requirements.txt
├── .env.example
├── data/<subject>/raw/       # your uploaded notes (created automatically)
├── chroma_db/<subject>/       # persisted vector index per subject
└── flashcards_store/<subject>.json  # your flashcard decks + review state
```

---

## 5. How the anti-hallucination guarantee works

1. **Retrieval gate**: your question is embedded and compared to your notes.
   If nothing scores above `RELEVANCE_THRESHOLD` (see `config.py`), the app
   refuses immediately — the LLM is never even called.
2. **Prompt gate**: when relevant chunks *are* found, the system prompt
   forces the model to answer only from that context, or emit an exact
   refusal token if the context doesn't actually cover the question. This
   catches weak partial-match cases the retrieval gate lets through.
3. **Citations**: every real answer is tied to the specific source
   chunk(s) it came from, so you can verify against your own notes.

Tune strictness by editing `RELEVANCE_THRESHOLD` in `config.py`
(higher = stricter refusal, lower = more permissive).

---

## 6. Notes / troubleshooting

- **"No GOOGLE_API_KEY found"** — make sure you created `.env` (not just
  `.env.example`) and restarted `streamlit run app.py`.
- **Answers seem too eager to refuse / too eager to answer** — adjust
  `RELEVANCE_THRESHOLD` in `config.py` (0–1 scale).
- **Rebuilding the index** fully replaces that subject's Chroma collection,
  so re-run it after adding or removing files.
- **Rate limit errors from Gemini** — the free tier has a requests-per-minute
  cap. If you hit it while indexing a large notes file, wait a minute and
  click "Build / rebuild index" again.
- Want a **fully local, zero-API-key** setup instead? Swap
  `GoogleGenerativeAIEmbeddings` and `ChatGoogleGenerativeAI` in
  `ingest.py` / `rag_chain.py` / `flashcards.py` for `HuggingFaceEmbeddings`
  and a local model via `ChatOllama` — the rest of the grounding/refusal/
  flashcard logic stays identical.
