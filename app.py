"""
Smart Study Buddy — Notes Q&A
Run with:  streamlit run app.py
"""
import streamlit as st
from datetime import date

import config
import ingest
import rag_chain
import flashcards as fc

st.set_page_config(page_title="Smart Study Buddy", page_icon="📚", layout="wide")

if not config.GOOGLE_API_KEY:
    st.error(
        "No GOOGLE_API_KEY found. Copy `.env.example` to `.env` and add your free "
        "Gemini key from https://aistudio.google.com/apikey, then restart the app."
    )
    st.stop()

# --------------------------------------------------------------------------
# Sidebar: subject selection / creation
# --------------------------------------------------------------------------
st.sidebar.title("📚 Smart Study Buddy")
st.sidebar.caption("A grounded Q&A tutor over YOUR notes.")

existing_subjects = ingest.list_subjects()
mode = st.sidebar.radio("Subject", ["Choose existing", "Create new"], horizontal=True)

if mode == "Create new" or not existing_subjects:
    subject = st.sidebar.text_input("New subject name", placeholder="e.g. Organic Chemistry")
else:
    subject = st.sidebar.selectbox("Select subject", existing_subjects)

if not subject:
    st.info("Enter or select a subject in the sidebar to get started.")
    st.stop()

subject = subject.strip()

st.sidebar.divider()
st.sidebar.subheader("Upload notes")
uploaded_files = st.sidebar.file_uploader(
    "PDF, DOCX, TXT, or MD files",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True,
)

if uploaded_files:
    if st.sidebar.button("Save uploaded files"):
        saved = ingest.save_uploaded_files(subject, uploaded_files)
        st.sidebar.success(f"Saved {len(saved)} file(s) to '{subject}'.")

current_files = ingest.list_subject_files(subject) if subject in ingest.list_subjects() else []
if current_files:
    st.sidebar.caption("Files in this subject:")
    for f in current_files:
        st.sidebar.write(f"• {f}")

if st.sidebar.button("🔨 Build / rebuild index", type="primary"):
    with st.spinner("Chunking notes and building the vector index..."):
        try:
            n_chunks = ingest.build_or_update_index(subject)
            st.sidebar.success(f"Indexed {n_chunks} chunks for '{subject}'.")
        except ValueError as e:
            st.sidebar.error(str(e))
        except Exception as e:
            st.sidebar.error(
                f"The AI provider returned an error: {e}\n\n"
                "If this mentions a model name (404/NOT_FOUND) or a quota "
                "(429/RESOURCE_EXHAUSTED), run `python list_models.py` in your "
                "terminal to see which models your key currently supports, then "
                "update GEMINI_CHAT_MODEL / GEMINI_EMBEDDING_MODEL in your .env file."
            )

has_index = ingest.subject_has_index(subject) if subject in ingest.list_subjects() else False

# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------
st.title(f"Studying: {subject}" if subject else "Smart Study Buddy")

tab_ask, tab_cards, tab_about = st.tabs(["💬 Ask a Question", "🗂️ Flashcards", "ℹ️ How grounding works"])

# ---- TAB 1: Q&A ------------------------------------------------------------
with tab_ask:
    if not has_index:
        st.warning("Upload notes and build the index for this subject first (sidebar).")
    else:
        if "history" not in st.session_state:
            st.session_state.history = {}
        st.session_state.history.setdefault(subject, [])

        question = st.text_input(
            "Ask an exam-style question from your notes",
            key=f"q_{subject}",
            placeholder="e.g. What is the difference between SN1 and SN2 reactions?",
        )
        ask_col, clear_col = st.columns([1, 1])
        ask = ask_col.button("Ask", type="primary")
        if clear_col.button("Clear history"):
            st.session_state.history[subject] = []

        if ask and question.strip():
            with st.spinner("Searching your notes..."):
                try:
                    result = rag_chain.answer_question(subject, question.strip())
                    st.session_state.history[subject].append((question.strip(), result))
                except Exception as e:
                    st.error(
                        f"The AI provider returned an error: {e}\n\n"
                        "If this mentions a model name (404/NOT_FOUND) or a quota "
                        "(429/RESOURCE_EXHAUSTED), run `python list_models.py` in your "
                        "terminal to see which models your key currently supports, then "
                        "update GEMINI_CHAT_MODEL / GEMINI_EMBEDDING_MODEL in your .env file."
                    )

        for q, result in reversed(st.session_state.history[subject]):
            with st.chat_message("user"):
                st.write(q)
            with st.chat_message("assistant"):
                if result.refused:
                    st.warning(result.answer)
                else:
                    st.write(result.answer)
                    with st.expander(f"📖 Sources ({len(result.citations)})"):
                        for c in result.citations:
                            page_str = f", p.{c.page + 1}" if isinstance(c.page, int) else ""
                            st.markdown(f"**[{c.index}] {c.source}{page_str}**")
                            st.caption(c.snippet)

# ---- TAB 2: Flashcards -----------------------------------------------------
with tab_cards:
    if not has_index:
        st.warning("Upload notes and build the index for this subject first (sidebar).")
    else:
        gen_col, review_col = st.columns(2)

        with gen_col:
            st.subheader("Generate new flashcards")
            topic = st.text_input("Topic (must be covered in your notes)", key=f"topic_{subject}")
            n_cards = st.slider("Number of cards", 3, 15, 5)
            if st.button("Generate flashcards"):
                if not topic.strip():
                    st.error("Enter a topic first.")
                else:
                    with st.spinner("Reading your notes and writing flashcards..."):
                        try:
                            new_cards = fc.generate_flashcards(subject, topic.strip(), n=n_cards)
                            st.success(f"Created {len(new_cards)} flashcard(s) on '{topic}'.")
                            for c in new_cards:
                                st.markdown(f"**Q:** {c.front}")
                                st.markdown(f"**A:** {c.back}")
                                st.divider()
                        except ValueError as e:
                            st.warning(str(e))

        with review_col:
            st.subheader("Review due cards (spaced repetition)")
            due = fc.get_due_cards(subject)
            all_cards = fc.get_all_cards(subject)
            st.caption(f"{len(due)} due today out of {len(all_cards)} total.")

            if not due:
                st.info("Nothing due right now — check back later or generate more cards.")
            else:
                card = due[0]
                st.markdown(f"**Topic:** {card.topic}  \n**Source:** {card.source}")
                st.markdown(f"### {card.front}")
                show_answer = st.toggle("Reveal answer", key=f"reveal_{card.id}")
                if show_answer:
                    st.success(card.back)
                    st.write("How well did you recall this?")
                    b1, b2, b3, b4 = st.columns(4)
                    if b1.button("Again", key=f"again_{card.id}"):
                        fc.review_card(subject, card.id, quality=1)
                        st.rerun()
                    if b2.button("Hard", key=f"hard_{card.id}"):
                        fc.review_card(subject, card.id, quality=3)
                        st.rerun()
                    if b3.button("Good", key=f"good_{card.id}"):
                        fc.review_card(subject, card.id, quality=4)
                        st.rerun()
                    if b4.button("Easy", key=f"easy_{card.id}"):
                        fc.review_card(subject, card.id, quality=5)
                        st.rerun()

        st.divider()
        if all_cards:
            with st.expander(f"📋 All flashcards for {subject} ({len(all_cards)})"):
                for c in sorted(all_cards, key=lambda x: x.due_date):
                    st.markdown(f"- **{c.front}** → {c.back}  \n  _due {c.due_date}, topic: {c.topic}_")
            if st.button("🗑️ Delete all flashcards for this subject"):
                fc.delete_all_cards(subject)
                st.rerun()

# ---- TAB 3: About -----------------------------------------------------------
with tab_about:
    st.markdown(
        """
### How refusal / anti-hallucination works

1. **Retrieval gate** — your question is embedded and compared against your
   notes in ChromaDB. If nothing scores above the relevance threshold
   (`config.RELEVANCE_THRESHOLD`), the app refuses immediately and never
   calls the LLM at all.
2. **Prompt gate** — even when relevant chunks are found, the LLM is
   instructed to answer *only* from those chunks and to emit a refusal
   sentinel if they don't actually cover the question. This catches cases
   where retrieval returns weak partial matches.
3. **Citations** — every non-refused answer shows exactly which file
   (and page, for PDFs) it drew from, so you can verify it yourself.

### How flashcard generation works

Flashcards are generated the same grounded way: your topic is used to
retrieve matching chunks, and the LLM is told to write Q/A pairs using
*only* that material — or to produce fewer cards rather than invent facts
if the material is thin.

### How spaced repetition works

Each flashcard is scheduled using the **SM-2 algorithm** (the same one
behind Anki/SuperMemo). Rating a card "Again/Hard/Good/Easy" updates its
ease factor and next-due date, so cards you know well appear less often
and cards you struggle with come back sooner.
        """
    )
