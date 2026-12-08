
from __future__ import annotations

import os
import re
import sqlite3
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import streamlit as st
from docx import Document
from openai import OpenAI
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

APP_TITLE = "Scribe — Research Workspace"
DB_PATH = Path("data/scribe.db")
SUPPORTED = ["pdf", "docx", "txt", "md"]
MODEL_DEFAULT = "gpt-4o-mini"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180
TOP_K = 5

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="✳️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Visual design -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f7f8fc; color: #182033; }
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e8ebf2; }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
.block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1440px; }
h1, h2, h3 { font-family: 'Manrope', sans-serif; color: #172033; letter-spacing: -0.025em; }
.hero {
  background: linear-gradient(115deg, #172b4d 0%, #263f70 60%, #435a91 100%);
  border-radius: 22px; padding: 1.7rem 2rem; color: white; margin-bottom: 1.2rem;
  box-shadow: 0 12px 35px rgba(28,49,87,.12);
}
.hero h1 { color: white; font-size: 2rem; margin: 0; }
.hero p { color: #dce6fa; margin: .45rem 0 0; font-size: 1rem; }
.eyebrow { text-transform: uppercase; letter-spacing: .12em; font-size: .72rem; font-weight: 700; color: #b9c9e9; }
.metric {
  background: white; border: 1px solid #e8ebf2; border-radius: 16px; padding: 1rem 1.15rem;
  box-shadow: 0 3px 12px rgba(23,32,51,.025);
}
.metric-label { color: #748098; font-size: .82rem; }
.metric-value { color: #172033; font-family: 'Manrope'; font-size: 1.8rem; font-weight: 800; margin-top: .12rem; }
.panel {
  background: white; border: 1px solid #e8ebf2; border-radius: 16px; padding: 1.1rem 1.2rem;
}
.muted { color: #748098; font-size: .88rem; }
.source-tag {
  display:inline-block; background:#eef3ff; color:#31558e; border:1px solid #dce6fb;
  border-radius:20px; padding:.18rem .55rem; font-size:.76rem; margin:.12rem .18rem .12rem 0;
}
div[data-testid="stChatMessage"] { background: white; border: 1px solid #e8ebf2; border-radius: 16px; }
.stButton button, .stDownloadButton button { border-radius: 10px; font-weight: 600; }
div[data-testid="stFileUploader"] { background:#fbfcff; border:1px dashed #cbd5e6; border-radius:14px; padding:.4rem; }
hr { border-color: #e8ebf2; }
</style>
""", unsafe_allow_html=True)


# ----------------------------- Database -----------------------------
def db_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    with db_connection() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                file_type TEXT,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                source_name TEXT,
                created_at TEXT NOT NULL
            )
        """)


init_db()


def load_sources() -> list[dict[str, Any]]:
    with db_connection() as con:
        rows = con.execute(
            "SELECT id, name, file_type, content, created_at FROM sources ORDER BY created_at DESC"
        ).fetchall()
    return [
        {"id": r[0], "name": r[1], "type": r[2], "content": r[3], "created_at": r[4]}
        for r in rows
    ]


def add_source(name: str, file_type: str, content: str):
    with db_connection() as con:
        con.execute(
            "INSERT OR REPLACE INTO sources(name,file_type,content,created_at) VALUES(?,?,?,?)",
            (name, file_type, content, datetime.now().isoformat(timespec="seconds")),
        )


def delete_source(source_id: int):
    with db_connection() as con:
        con.execute("DELETE FROM sources WHERE id=?", (source_id,))


def load_notes() -> list[dict[str, Any]]:
    with db_connection() as con:
        rows = con.execute(
            "SELECT id,title,body,source_name,created_at FROM notes ORDER BY created_at DESC"
        ).fetchall()
    return [
        {"id": r[0], "title": r[1], "body": r[2], "source": r[3], "created_at": r[4]}
        for r in rows
    ]


def save_note(title: str, body: str, source_name: str | None):
    with db_connection() as con:
        con.execute(
            "INSERT INTO notes(title,body,source_name,created_at) VALUES(?,?,?,?)",
            (title, body, source_name, datetime.now().isoformat(timespec="seconds")),
        )


def delete_note(note_id: int):
    with db_connection() as con:
        con.execute("DELETE FROM notes WHERE id=?", (note_id,))


# ----------------------------- File processing -----------------------------
def extract_document(uploaded_file) -> str:
    filename = uploaded_file.name.lower()
    data = uploaded_file.getvalue()
    if filename.endswith(".pdf"):
        reader = PdfReader(BytesIO(data))
        pages = []
        for page_no, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {page_no}]\n{text}")
        return "\n\n".join(pages)
    if filename.endswith(".docx"):
        doc = Document(BytesIO(data))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)
    if filename.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="replace")
    raise ValueError("Unsupported document format.")


def split_text(text: str) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    output, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + CHUNK_SIZE // 2, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            output.append(piece)
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return output


def all_passages(sources: list[dict[str, Any]]) -> list[dict[str, str]]:
    passages = []
    for source in sources:
        for index, chunk in enumerate(split_text(source["content"]), start=1):
            passages.append({
                "source": source["name"],
                "passage": str(index),
                "text": chunk,
            })
    return passages


def search_passages(query: str, sources: list[dict[str, Any]], limit: int = TOP_K):
    passages = all_passages(sources)
    if not passages or not query.strip():
        return []
    texts = [p["text"] for p in passages]
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(texts + [query])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
        ranked = scores.argsort()[::-1]
        return [passages[i] for i in ranked[:limit] if scores[i] > 0]
    except ValueError:
        return []


# ----------------------------- AI integration -----------------------------
def api_key() -> str:
    value = os.getenv("OPENAI_API_KEY", "")
    try:
        value = st.secrets.get("OPENAI_API_KEY", value)
    except Exception:
        pass
    return value


def ai_completion(system: str, prompt: str, model: str) -> str:
    key = api_key()
    if not key:
        raise RuntimeError(
            "OpenAI API key is missing. Add it in Settings or set OPENAI_API_KEY."
        )
    client = OpenAI(api_key=key)
    result = client.chat.completions.create(
        model=model,
        temperature=0.25,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    return result.choices[0].message.content or ""


def passages_context(passages: list[dict[str, str]]) -> str:
    if not passages:
        return "No relevant passages were retrieved."
    return "\n\n---\n\n".join(
        f"[Source: {p['source']} | Passage {p['passage']}]\n{p['text']}"
        for p in passages
    )


def answer_from_sources(question: str, sources: list[dict[str, Any]], model: str):
    passages = search_passages(question, sources)
    system = (
        "You are Scribe, a precise document research assistant. Answer using only "
        "the provided source passages. If the sources do not support an answer, say "
        "that clearly. Cite factual claims inline in this exact style: "
        "[Source: filename, Passage N]. Never invent citations or page numbers. "
        "Be clear, helpful, and concise."
    )
    prompt = f"USER QUESTION:\n{question}\n\nSOURCE PASSAGES:\n{passages_context(passages)}"
    return ai_completion(system, prompt, model), passages


def generate_from_sources(task: str, sources: list[dict[str, Any]], model: str):
    query = {
        "summary": "main ideas central themes important facts overview",
        "insights": "key findings important insights conclusions evidence",
        "questions": "important questions concepts definitions",
    }.get(task, task)
    passages = search_passages(query, sources, limit=10)
    instructions = {
        "summary": "Write a structured summary with a short overview, main themes, key facts, and takeaways.",
        "insights": "Extract 5–10 key insights. Explain why each matters and cite its source passage.",
        "questions": "Create 8 useful study questions with concise answers, grounded in the documents.",
    }.get(task, task)
    system = (
        "You are an academic research assistant. Use only the provided passages. "
        "Do not fabricate details. Cite important claims as [Source: filename, Passage N]."
    )
    prompt = f"{instructions}\n\nSOURCE PASSAGES:\n{passages_context(passages)}"
    return ai_completion(system, prompt, model), passages


# ----------------------------- Session state -----------------------------
if "chat" not in st.session_state:
    st.session_state.chat = []
if "active_page" not in st.session_state:
    st.session_state.active_page = "Overview"
if "last_generated" not in st.session_state:
    st.session_state.last_generated = None

sources = load_sources()
notes = load_notes()

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("## ✳️ Scribe")
    st.caption("Your AI research workspace")
    st.divider()
    pages = ["Overview", "Sources", "AI Chat", "Notebook", "Insights & Summary", "Settings"]
    for page in pages:
        icon = {
            "Overview": "⌂", "Sources": "▤", "AI Chat": "◌",
            "Notebook": "▧", "Insights & Summary": "✧", "Settings": "⚙",
        }[page]
        if st.button(f"{icon}  {page}", key=f"nav_{page}", use_container_width=True,
                     type="primary" if st.session_state.active_page == page else "secondary"):
            st.session_state.active_page = page
            st.rerun()
    st.divider()
    st.markdown("**Current workspace**")
    st.markdown(f"<span class='source-tag'>{len(sources)} sources</span>"
                f"<span class='source-tag'>{len(notes)} notes</span>",
                unsafe_allow_html=True)
    st.caption("Documents and notes are stored locally in data/scribe.db.")


# ----------------------------- Header and metrics -----------------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">PERSONAL KNOWLEDGE WORKSPACE</div>
  <h1>Research with clarity.</h1>
  <p>Bring your sources together, ask better questions, and turn information into insight.</p>
</div>
""", unsafe_allow_html=True)

total_words = sum(len(s["content"].split()) for s in sources)
col1, col2, col3, col4 = st.columns(4)
for col, label, value in [
    (col1, "Sources", len(sources)),
    (col2, "Words indexed", f"{total_words:,}"),
    (col3, "Saved notes", len(notes)),
    (col4, "Chat messages", len(st.session_state.chat)),
]:
    with col:
        st.markdown(
            f"<div class='metric'><div class='metric-label'>{label}</div>"
            f"<div class='metric-value'>{value}</div></div>",
            unsafe_allow_html=True,
        )

model = st.session_state.get("selected_model", MODEL_DEFAULT)
page = st.session_state.active_page

# ----------------------------- Overview -----------------------------
if page == "Overview":
    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Welcome to your research space")
        st.markdown(
            "Start by adding your reading materials. Scribe can search across your "
            "sources, answer questions with references, and help you save useful findings."
        )
        a, b = st.columns(2)
        with a:
            st.markdown("<div class='panel'><h3>▤ Sources</h3>"
                        "<p class='muted'>Upload and manage PDFs, Word documents, and text files.</p></div>",
                        unsafe_allow_html=True)
        with b:
            st.markdown("<div class='panel'><h3>◌ AI Chat</h3>"
                        "<p class='muted'>Ask questions and explore your materials with citations.</p></div>",
                        unsafe_allow_html=True)
        st.write("")
        if st.button("＋ Add your first source", type="primary"):
            st.session_state.active_page = "Sources"
            st.rerun()
    with right:
        st.subheader("Recent sources")
        if sources:
            for source in sources[:5]:
                st.markdown(
                    f"<div class='panel' style='margin-bottom:.55rem'>"
                    f"📄 <b>{source['name']}</b><br>"
                    f"<span class='muted'>{source['type'].upper()} · {source['created_at'][:10]}</span></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown("<div class='panel muted'>Your workspace is empty. Upload a document to get started.</div>",
                        unsafe_allow_html=True)
    st.write("")
    st.subheader("A simple workflow")
    steps = st.columns(3)
    for col, number, title, desc in [
        (steps[0], "01", "Add sources", "Bring your documents into one workspace."),
        (steps[1], "02", "Ask & explore", "Chat with your sources and inspect citations."),
        (steps[2], "03", "Save insights", "Keep useful notes and generate study materials."),
    ]:
        with col:
            st.markdown(
                f"<div class='panel'><span class='muted'>{number}</span>"
                f"<h3>{title}</h3><p class='muted'>{desc}</p></div>",
                unsafe_allow_html=True,
            )

# ----------------------------- Sources -----------------------------
elif page == "Sources":
    st.subheader("Source library")
    st.caption("Add PDFs, Word documents, and text files to your knowledge base.")
    uploads = st.file_uploader(
        "Drop files here or browse",
        type=SUPPORTED,
        accept_multiple_files=True,
        help="Supported: PDF, DOCX, TXT, MD. Files are stored in the local SQLite database.",
    )
    if st.button("Import selected sources", type="primary", disabled=not uploads):
        added, errors = 0, []
        for file in uploads or []:
            try:
                content = extract_document(file)
                if not content.strip():
                    errors.append(f"{file.name}: no readable text found.")
                    continue
                add_source(file.name, file.name.rsplit(".", 1)[-1].lower(), content)
                added += 1
            except Exception as exc:
                errors.append(f"{file.name}: {exc}")
        if added:
            st.success(f"Imported {added} source(s).")
        for error in errors:
            st.warning(error)
        st.rerun()

    st.divider()
    sources = load_sources()
    if not sources:
        st.info("No sources yet. Upload a document above to build your knowledge base.")
    else:
        search_filter = st.text_input("Filter sources", placeholder="Search by filename…")
        visible = [s for s in sources if search_filter.lower() in s["name"].lower()]
        for source in visible:
            with st.container(border=True):
                c1, c2, c3 = st.columns([5, 1.2, 1])
                with c1:
                    st.markdown(f"**📄 {source['name']}**")
                    st.caption(f"{source['type'].upper()} · {len(source['content'].split()):,} words · Added {source['created_at'][:10]}")
                with c2:
                    if st.button("Preview", key=f"preview_{source['id']}"):
                        st.session_state[f"show_source_{source['id']}"] = not st.session_state.get(f"show_source_{source['id']}", False)
                with c3:
                    if st.button("Delete", key=f"delete_{source['id']}"):
                        delete_source(source["id"])
                        st.rerun()
                if st.session_state.get(f"show_source_{source['id']}", False):
                    st.text_area("Extracted text", source["content"][:8000],
                                 height=220, key=f"text_{source['id']}", disabled=True)
        if not visible:
            st.caption("No source matches that filter.")

# ----------------------------- AI Chat -----------------------------
elif page == "AI Chat":
    st.subheader("Chat with your sources")
    st.caption("Answers are grounded in retrieved passages from your knowledge base.")
    sources = load_sources()
    if not sources:
        st.info("Add at least one source before starting a document chat.")
        if st.button("Go to Sources"):
            st.session_state.active_page = "Sources"
            st.rerun()
    else:
        for item in st.session_state.chat:
            with st.chat_message(item["role"]):
                st.markdown(item["content"])
                if item.get("passages"):
                    with st.expander("Supporting source passages"):
                        for passage in item["passages"]:
                            st.markdown(f"**{passage['source']} · Passage {passage['passage']}**")
                            st.caption(passage["text"][:1000])
        prompt = st.chat_input("Ask a question about your sources…")
        if prompt:
            st.session_state.chat.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Searching your sources…"):
                    try:
                        response, used = answer_from_sources(prompt, sources, model)
                        st.markdown(response)
                        if used:
                            with st.expander("Supporting source passages"):
                                for passage in used:
                                    st.markdown(f"**{passage['source']} · Passage {passage['passage']}**")
                                    st.caption(passage["text"][:1000])
                        st.session_state.chat.append({
                            "role": "assistant", "content": response, "passages": used
                        })
                    except Exception as exc:
                        st.error(str(exc))
        if st.session_state.chat and st.button("Clear conversation"):
            st.session_state.chat = []
            st.rerun()

# ----------------------------- Notebook -----------------------------
elif page == "Notebook":
    st.subheader("Your notebook")
    st.caption("Save insights, notes, and useful quotations from your research.")
    with st.form("save_note_form", clear_on_submit=True):
        note_title = st.text_input("Note title", placeholder="e.g. Main argument of chapter 2")
        note_body = st.text_area("Your note or quotation", height=150,
                                 placeholder="Write an insight, paste a useful quote, or record a question…")
        source_options = ["Not linked"] + [s["name"] for s in load_sources()]
        linked_source = st.selectbox("Link to source (optional)", source_options)
        submitted = st.form_submit_button("Save to notebook", type="primary")
        if submitted:
            if note_title.strip() and note_body.strip():
                save_note(note_title.strip(), note_body.strip(),
                          None if linked_source == "Not linked" else linked_source)
                st.success("Note saved.")
                st.rerun()
            else:
                st.warning("Please provide both a title and note content.")

    st.divider()
    notes = load_notes()
    st.markdown(f"### Saved notes ({len(notes)})")
    if not notes:
        st.info("Your notebook is empty. Save an insight or quotation using the form above.")
    else:
        for note in notes:
            with st.container(border=True):
                top1, top2 = st.columns([5, 1])
                with top1:
                    st.markdown(f"**{note['title']}**")
                    st.caption(f"{note['source'] or 'No source linked'} · {note['created_at'][:16].replace('T', ' ')}")
                with top2:
                    if st.button("Delete", key=f"note_delete_{note['id']}"):
                        delete_note(note["id"])
                        st.rerun()
                st.markdown(note["body"])
        export = "\n\n".join(
            f"# {n['title']}\n\nSource: {n['source'] or 'Not linked'}\n\n{n['body']}"
            for n in notes
        )
        st.download_button("Download notebook as Markdown", export,
                           file_name="scribe_notebook.md", mime="text/markdown")

# ----------------------------- Insights and summary -----------------------------
elif page == "Insights & Summary":
    st.subheader("Insights & summaries")
    st.caption("Transform your uploaded sources into concise, structured learning material.")
    sources = load_sources()
    if not sources:
        st.info("Add documents to generate summaries and insights.")
    else:
        task = st.radio("Choose an output", ["summary", "insights", "questions"],
                        format_func=lambda x: {
                            "summary": "Document summary",
                            "insights": "Key insights",
                            "questions": "Study questions & answers",
                        }[x], horizontal=True)
        focus = st.text_input("Optional focus", placeholder="e.g. focus on methodology, chapter 3, or key definitions")
        if st.button("Generate", type="primary"):
            with st.spinner("Reading relevant passages and generating your output…"):
                try:
                    output, refs = generate_from_sources(task, sources, model)
                    st.session_state.last_generated = {
                        "task": task, "output": output, "passages": refs
                    }
                except Exception as exc:
                    st.error(str(exc))
        generated = st.session_state.last_generated
        if generated:
            st.divider()
            st.markdown(f"### {generated['task'].replace('_', ' ').title()}")
            st.markdown(generated["output"])
            if generated.get("passages"):
                with st.expander("Sources used"):
                    for passage in generated["passages"]:
                        st.markdown(f"**{passage['source']} · Passage {passage['passage']}**")
                        st.caption(passage["text"][:900])
            st.download_button(
                "Download result",
                generated["output"],
                file_name=f"scribe_{generated['task']}.md",
                mime="text/markdown",
            )
            if st.button("Save this result to notebook"):
                save_note(
                    f"Generated {generated['task'].replace('_', ' ')}",
                    generated["output"],
                    None,
                )
                st.success("Saved to notebook.")

# ----------------------------- Settings -----------------------------
elif page == "Settings":
    st.subheader("Settings & configuration")
    st.caption("Configure your AI connection and workspace preferences.")
    st.markdown("### AI provider")
    st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], key="selected_model")
    configured = bool(api_key())
    if configured:
        st.success("OpenAI API key detected.")
    else:
        st.warning("No OpenAI API key detected. Add one to enable chat and generation.")
    st.markdown("**Configure your key**")
    st.code('OPENAI_API_KEY = "your-api-key-here"', language="toml")
    st.caption("Recommended location: .streamlit/secrets.toml. Never commit this file to Git.")
    st.markdown("### Workspace information")
    st.write(f"Database: `{DB_PATH}`")
    st.write(f"Stored sources: {len(load_sources())}")
    st.write(f"Saved notes: {len(load_notes())}")
    st.markdown("### Privacy")
    st.info(
        "Documents and notes are stored in a local SQLite database on the machine "
        "running this app. When you use AI chat or generation, retrieved document "
        "passages are sent to OpenAI. Avoid uploading confidential material unless "
        "you are comfortable with that processing."
    )
