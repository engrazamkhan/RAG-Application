"""
PDF Intelligence - a NotebookLM-style RAG workspace (Streamlit).

Mobile-first: no sidebar. Three views (Sources / Chat / Studio) switched from a
control at the top, so every action is reachable with one thumb on a phone.

Stack: PyMuPDF + python-docx + python-pptx + openpyxl + Tesseract OCR (extraction),
youtube-transcript-api (YouTube captions), sentence-transformers (embeddings),
FAISS (vector search), Groq (LLM).
"""

import hashlib
import io
import ipaddress
import os
import re
import socket
from urllib.parse import unquote, urlparse

import numpy as np
import streamlit as st

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
APP_TITLE = "PDF Intelligence"
SUPPORTED_TYPES = ["pdf", "docx", "pptx", "xlsx", "txt", "md", "csv", "png", "jpg", "jpeg", "webp"]
MAX_TOTAL_MB = 80
MAX_CHUNKS_PER_DOC = 4000
MAX_OCR_PAGES = 30
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 6
MAX_CHAT_CONTEXT_CHARS = 9000

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

SOURCES, CHAT, STUDIO = "📄 Sources", "💬 Chat", "✨ Studio"

ICONS = {
    "drive": "☁️",
    "pdf": "📕", "docx": "📘", "pptx": "📙", "xlsx": "📗", "txt": "📄", "md": "📄",
    "csv": "📊", "png": "🖼️", "jpg": "🖼️", "jpeg": "🖼️", "webp": "🖼️",
    "web": "🌐", "youtube": "🎬", "paste": "📝",
}

STUDIO_PROMPTS = {
    "📝 Summary": "Write a clear, well-structured summary of the sources. Start with a 2-3 sentence overview, then cover the main sections with short headings.",
    "🔑 Key points": "List the 10 most important points from the sources as concise bullet points. Bold the key term in each bullet.",
    "❓ FAQ": "Write a FAQ of 8 questions a newcomer would ask about these sources, each with a short, accurate answer.",
    "🎓 Study guide": "Create a study guide: key concepts with definitions, 5 short-answer questions, and a glossary of important terms.",
    "📋 Briefing": "Write a one-page briefing document: purpose, key findings, important figures or dates, and recommended next steps.",
}

# --------------------------------------------------------------------------- #
# Page + styling
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  color-scheme: light only !important;
  --bg: #f4f7fc;
  --surface: #ffffff;
  --line: #dbe3f0;
  --ink: #0f172a;
  --muted: #334155;
  --accent: #4f46e5;
  --accent-hover: #4338ca;
  --accent-soft: #eef2ff;
  --accent-faint: #e0e7ff;
  --radius: 20px;
}

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
  color-scheme: light only !important;
  background-color: var(--bg) !important;
  color: var(--ink) !important;
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
  background: radial-gradient(circle at top right, #e0e7ff 0%, #f4f7fc 42%, #f8fafc 100%) !important;
}

/* Remove Streamlit chrome and theme/settings menus */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"], header[data-testid="stHeader"],
.stAppDeployButton, [data-testid="manageAppButton"], [class*="viewerBadge"] {
  display: none !important;
}

.block-container {
  max-width: 860px;
  padding: 1.2rem 1.1rem calc(7.5rem + env(safe-area-inset-bottom));
}

/* Top bar */
.topbar {
  display: flex;
  align-items: center;
  gap: .85rem;
  padding: .35rem 0 1.1rem;
}
.logo {
  width: 46px;
  height: 46px;
  border-radius: 15px;
  background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%);
  color: #ffffff;
  box-shadow: 0 6px 16px rgba(79, 70, 229, 0.25);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.4rem;
  flex: none;
}
.ttl {
  font-weight: 700;
  font-size: 1.25rem;
  letter-spacing: -.015em;
  line-height: 1.2;
  color: var(--ink);
}
.sub {
  color: var(--muted);
  font-size: .86rem;
}
.pill {
  margin-left: auto;
  background: var(--surface);
  border: 1px solid #c7d2fe;
  color: var(--accent);
  font-weight: 600;
  box-shadow: 0 2px 6px rgba(79, 70, 229, 0.06);
  border-radius: 999px;
  padding: .35rem .9rem;
  font-size: .8rem;
  white-space: nowrap;
}

/* Section titles */
.section-title {
  font-weight: 700;
  font-size: 1.02rem;
  color: var(--ink);
  margin: 1.4rem 0 .65rem;
  display: flex;
  align-items: center;
  gap: .5rem;
}
.count {
  background: var(--accent-faint);
  color: var(--accent);
  font-weight: 700;
  border-radius: 999px;
  padding: .1rem .6rem;
  font-size: .78rem;
}

/* View switcher */
[data-testid="stButtonGroup"] {
  width: 100%;
}
[data-testid="stButtonGroup"] > div {
  width: 100%;
  display: flex;
  background: #e2e8f0;
  border-radius: 999px;
  padding: 4px;
  gap: 4px;
  box-shadow: inset 0 1px 2px rgba(15, 23, 42, 0.08);
}
[data-testid="stButtonGroup"] button {
  flex: 1 1 0;
  min-width: 0;
  border: 0 !important;
  border-radius: 999px !important;
  background: transparent !important;
  color: #0f172a !important;
  min-height: 44px;
  padding: .45rem .6rem !important;
  font-size: .92rem !important;
  font-weight: 600;
  white-space: nowrap !important;
  overflow: visible !important;
  text-overflow: clip !important;
  transition: all .18s ease;
}
[data-testid="stButtonGroup"] button p,
[data-testid="stButtonGroup"] button span,
[data-testid="stButtonGroup"] button div {
  color: inherit !important;
  white-space: nowrap !important;
  overflow: visible !important;
  text-overflow: clip !important;
}
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[kind*="Active"] {
  background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%) !important;
  color: #ffffff !important;
  box-shadow: 0 3px 10px rgba(79, 70, 229, 0.28);
}

/* Keep columns side by side on phones */
div[data-testid="stHorizontalBlock"] {
  flex-wrap: nowrap !important;
  gap: .55rem !important;
}
div[data-testid="stColumn"], div[data-testid="column"] {
  min-width: 0 !important;
}

/* Buttons: 44px touch targets */
.stButton > button, .stDownloadButton > button {
  border-radius: 999px;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--ink);
  min-height: 44px;
  font-weight: 600;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--accent);
  color: var(--accent);
  background: var(--accent-soft);
  transform: translateY(-1px);
}
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%);
  color: #ffffff !important;
  border: 0;
  box-shadow: 0 4px 14px rgba(79, 70, 229, 0.3);
}
.stButton > button[kind="primary"]:hover {
  background: linear-gradient(135deg, #4338ca 0%, #0284c7 100%);
  color: #ffffff !important;
  box-shadow: 0 6px 18px rgba(79, 70, 229, 0.38);
}
.stButton > button:disabled {
  opacity: 0.45;
  box-shadow: none;
  transform: none;
}

/* Upload zone */
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] {
  border: 2px dashed #818cf8;
  background: linear-gradient(180deg, #ffffff 0%, #eef2ff 100%);
  border-radius: var(--radius);
  padding: 1.4rem 1rem;
  color: var(--ink);
}
[data-testid="stFileUploaderDropzone"] button {
  border-radius: 999px;
  background: var(--accent);
  color: #ffffff;
  border: 0;
  min-height: 44px;
  padding: 0 1.4rem;
  font-weight: 600;
  box-shadow: 0 3px 10px rgba(79, 70, 229, 0.25);
}
[data-testid="stFileUploaderDropzone"] button:hover {
  background: var(--accent-hover);
  color: #ffffff;
}

/* Source cards */
[data-testid="stVerticalBlockBorderWrapper"] {
  border-radius: 16px;
  border: 1px solid var(--line);
  background: var(--surface);
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}
[data-testid="stCheckbox"] label {
  font-weight: 600;
  color: var(--ink);
}

/* Expanders and tabs */
[data-testid="stExpander"] {
  border-radius: 16px;
  border: 1px solid var(--line);
  background: var(--surface);
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}
[data-testid="stExpander"] summary {
  min-height: 44px;
  font-weight: 600;
  color: var(--ink);
}

/* Inputs */
input, textarea {
  font-size: 16px !important;
  background-color: #ffffff !important;
  color: var(--ink) !important;
}

/* Chat */
[data-testid="stChatMessage"] {
  background: transparent;
  padding: .5rem 0;
  gap: .65rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: linear-gradient(135deg, #eef2ff 0%, #e0f2fe 100%);
  border: 1px solid #c7d2fe;
  border-radius: 18px;
  padding: .8rem 1.05rem;
}
[data-testid="stBottom"], [data-testid="stBottom"] > div {
  background: rgba(244, 247, 252, 0.92) !important;
  backdrop-filter: blur(8px);
}
[data-testid="stChatInput"] {
  border-radius: 28px;
  border: 1.5px solid #c7d2fe;
  background: var(--surface);
  box-shadow: 0 4px 16px rgba(79, 70, 229, 0.12);
}
[data-testid="stChatInput"] textarea {
  font-size: 16px !important;
}

/* Empty state */
.empty {
  background: var(--surface);
  border: 1.5px dashed #cbd5e1;
  border-radius: var(--radius);
  padding: 2.2rem 1.2rem;
  text-align: center;
  color: var(--muted);
}
.empty .big {
  font-size: 2.2rem;
  margin-bottom: .35rem;
}
.empty b {
  color: var(--ink);
  display: block;
  font-size: 1.08rem;
  margin-bottom: .25rem;
}

@media (max-width: 640px) {
  .block-container {
    padding: .75rem .75rem calc(7.5rem + env(safe-area-inset-bottom));
  }
  [data-testid="stFileUploaderDropzoneInstructions"] {
    display: none;
  }
  .ttl {
    font-size: 1.1rem;
  }
  [data-testid="stButtonGroup"] button {
    font-size: .82rem !important;
    padding: .4rem .35rem !important;
  }
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def init_state():
    ss = st.session_state
    ss.setdefault("docs", {})          # id -> document dict
    ss.setdefault("messages", [])      # chat history
    ss.setdefault("nav", SOURCES)
    ss.setdefault("up_n", 0)           # bumped to reset upload widgets
    ss.setdefault("notices", [])
    ss.setdefault("index", None)
    ss.setdefault("flat", [])
    ss.setdefault("index_sig", None)
    ss.setdefault("studio", [])


def go(view):
    st.session_state.nav = view


def ask(text):
    st.session_state.pending = text


def remove_doc(doc_id):
    st.session_state.docs.pop(doc_id, None)
    st.session_state.index_sig = None


def notify(level, msg):
    st.session_state.notices.append((level, msg))


def active_docs():
    return [d for d in st.session_state.docs.values() if d["active"]]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading embedding model…")
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@st.cache_resource
def ocr_available():
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def groq_client():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets["GROQ_API_KEY"]
        except Exception:
            key = None
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it in Streamlit secrets or as an environment variable.")
    from groq import Groq
    return Groq(api_key=key)


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
def ocr_image(img):
    if not ocr_available():
        raise RuntimeError("OCR is not available on this server (install tesseract-ocr in packages.txt).")
    import pytesseract
    return pytesseract.image_to_string(img.convert("RGB")).strip()


def extract_pdf(data):
    import fitz
    from PIL import Image
    doc = fitz.open(stream=data, filetype="pdf")
    if doc.needs_pass:
        raise ValueError("This PDF is password-protected.")
    segs, ocr_used = [], 0
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if len(text) < 25 and ocr_available() and ocr_used < MAX_OCR_PAGES:
            pix = page.get_pixmap(dpi=150)
            text = ocr_image(Image.open(io.BytesIO(pix.tobytes("png"))))
            ocr_used += 1
        if text:
            segs.append((f"p. {i + 1}", text))
    return segs


def extract_docx(data):
    from docx import Document
    d = Document(io.BytesIO(data))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        for row in t.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return [(None, "\n".join(parts))]


def extract_pptx(data):
    from pptx import Presentation
    prs = Presentation(io.BytesIO(data))
    segs = []
    for i, slide in enumerate(prs.slides, 1):
        lines = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
                lines.append(shape.text_frame.text.strip())
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    lines.append(" | ".join(c.text.strip() for c in row.cells if c.text.strip()))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            lines.append("Notes: " + slide.notes_slide.notes_text_frame.text.strip())
        if lines:
            segs.append((f"slide {i}", "\n".join(lines)))
    return segs


def extract_xlsx(data):
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    segs = []
    for ws in wb.worksheets:
        lines = []
        for n, row in enumerate(ws.iter_rows(values_only=True)):
            if n >= 5000:
                break
            line = " | ".join(str(c) for c in row if c is not None and str(c).strip())
            if line:
                lines.append(line)
        if lines:
            segs.append((f"sheet {ws.title}", "\n".join(lines)))
    return segs


def extract_image(data):
    from PIL import Image
    text = ocr_image(Image.open(io.BytesIO(data)))
    return [(None, text)] if text else []


def extract(ext, data):
    if ext == "pdf":
        return extract_pdf(data)
    if ext == "docx":
        return extract_docx(data)
    if ext == "pptx":
        return extract_pptx(data)
    if ext == "xlsx":
        return extract_xlsx(data)
    if ext in ("png", "jpg", "jpeg", "webp"):
        return extract_image(data)
    return [(None, data.decode("utf-8", errors="ignore"))]


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if cut > start + size * 0.5:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# --------------------------------------------------------------------------- #
# Ingestion + index
# --------------------------------------------------------------------------- #
def fmt_size(n):
    return f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:.1f} MB"


def add_document(doc_id, name, kind, segments, size):
    chunks = []
    for loc, text in segments:
        for piece in chunk_text(text):
            chunks.append({"text": piece, "loc": loc or f"part {len(chunks) + 1}"})
            if len(chunks) >= MAX_CHUNKS_PER_DOC:
                break
    if not chunks:
        raise ValueError("No readable text found in this source.")
    emb = embedder().encode(
        [c["text"] for c in chunks], batch_size=32, normalize_embeddings=True, show_progress_bar=False
    ).astype("float32")
    st.session_state.docs[doc_id] = {
        "id": doc_id, "name": name, "kind": kind, "chunks": chunks,
        "emb": emb, "size": size, "active": True,
    }


def process_items(items):
    """items: list of (display_name, bytes, kind). Adds each, then resets the upload widgets."""
    ss = st.session_state
    added = 0
    with st.status("Adding sources…", expanded=True) as status:
        for name, data, kind in items:
            try:
                doc_id = hashlib.md5(data).hexdigest()[:12]
                if doc_id in ss.docs:
                    notify("warning", f"“{name}” is already in your sources.")
                    continue
                total = sum(d["size"] for d in ss.docs.values()) + len(data)
                if total > MAX_TOTAL_MB * 1024 * 1024:
                    notify("error", f"“{name}” would exceed the {MAX_TOTAL_MB} MB limit. Remove a source first.")
                    continue
                st.write(f"Reading {name}…")
                segs = extract(kind, data)
                add_document(doc_id, name, kind, segs, len(data))
                added += 1
                notify("success", f"Added “{name}”.")
            except Exception as e:
                notify("error", f"Couldn't add “{name}”: {e}")
        status.update(label=f"Done. {added} source(s) added.", state="complete", expanded=False)
    ss.up_n += 1
    st.rerun()


def ensure_index():
    ss = st.session_state
    act = active_docs()
    sig = tuple(d["id"] for d in act)
    if sig == ss.index_sig:
        return
    if not act:
        ss.index, ss.flat = None, []
    else:
        import faiss
        embs = np.vstack([d["emb"] for d in act]).astype("float32")
        index = faiss.IndexFlatIP(embs.shape[1])
        index.add(embs)
        ss.index = index
        ss.flat = [
            {"text": c["text"], "loc": c["loc"], "source": d["name"]}
            for d in act for c in d["chunks"]
        ]
    ss.index_sig = sig


def retrieve(query, k=TOP_K):
    ensure_index()
    index = st.session_state.index
    if index is None:
        return []
    q = embedder().encode([query], normalize_embeddings=True).astype("float32")
    _, ids = index.search(q, min(k, index.ntotal))
    return [st.session_state.flat[i] for i in ids[0] if i >= 0]


def sample_context(max_chars=14000):
    ensure_index()
    flat = st.session_state.flat
    if not flat:
        return ""
    total = sum(len(c["text"]) for c in flat)
    if total <= max_chars:
        picks = flat
    else:
        avg = total / len(flat)
        n = max(1, int(max_chars // avg))
        picks = [flat[i] for i in sorted(set(np.linspace(0, len(flat) - 1, n).astype(int)))]
    return "\n\n".join(f"({c['source']}, {c['loc']})\n{c['text']}" for c in picks)


# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #
CHAT_SYSTEM = (
    "You are a careful research assistant. Answer using ONLY the numbered SOURCES provided. "
    "Cite sources inline like [1] or [2][3] right after the claim they support. "
    "If the sources do not contain the answer, say so plainly and do not guess. "
    "Write in clear, concise Markdown."
)


def build_messages(question, history, hits, max_chars=MAX_CHAT_CONTEXT_CHARS):
    parts, total = [], 0
    for n, h in enumerate(hits, 1):
        block = f"[{n}] ({h['source']}, {h['loc']})\n{h['text']}"
        if total + len(block) > max_chars and parts:
            break
        parts.append(block)
        total += len(block)
    ctx = "\n\n".join(parts)
    msgs = [{"role": "system", "content": CHAT_SYSTEM}]
    msgs += [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    msgs.append({"role": "user", "content": f"SOURCES:\n{ctx}\n\nQUESTION: {question}"})
    return msgs


def stream_answer(msgs):
    resp = groq_client().chat.completions.create(
        model=GROQ_MODEL, messages=msgs, temperature=0.2, max_tokens=1200, stream=True
    )
    for ch in resp:
        piece = ch.choices[0].delta.content
        if piece:
            yield piece


def complete(msgs, max_tokens=1600):
    r = groq_client().chat.completions.create(
        model=GROQ_MODEL, messages=msgs, temperature=0.3, max_tokens=max_tokens
    )
    return r.choices[0].message.content


# --------------------------------------------------------------------------- #
# Web, YouTube & Drive source helpers
# --------------------------------------------------------------------------- #
def is_public_url(url):
    try:
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            return False
        for info in socket.getaddrinfo(p.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
        return True
    except Exception:
        return False


def extract_youtube_id(url):
    try:
        p = urlparse(url)
        host = (p.hostname or "").lower()
        if host == "youtu.be":
            vid = p.path.strip("/").split("/")[0]
            return vid if re.fullmatch(r"[A-Za-z0-9_-]{6,}", vid) else None
        if host in ("youtube.com", "www.youtube.com", "m.youtube.com"):
            if p.path == "/watch":
                m = re.search(r"[?&]v=([A-Za-z0-9_-]{6,})", url)
                return m.group(1) if m else None
            m = re.match(r"^/(?:live|shorts|embed)/([A-Za-z0-9_-]{6,})", p.path)
            return m.group(1) if m else None
    except Exception:
        return None
    return None


def fetch_youtube_transcript(url):
    vid = extract_youtube_id(url)
    if not vid:
        raise ValueError("Could not extract a valid YouTube video ID from that link.")
    from youtube_transcript_api import YouTubeTranscriptApi
    fetched = YouTubeTranscriptApi().fetch(vid)
    lines = []
    for item in fetched:
        txt = (getattr(item, "text", None) or "").strip()
        if txt:
            lines.append(txt)
    if not lines:
        raise ValueError("No transcript captions were available for this YouTube video.")
    return f"YouTube ({vid})", "\n".join(lines)


def fetch_url(url):
    import requests
    from bs4 import BeautifulSoup
    if not is_public_url(url):
        raise ValueError("Enter a public http(s) link.")
    if extract_youtube_id(url):
        return fetch_youtube_transcript(url)
    r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0 (PDF Intelligence)"})
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header", "noscript", "aside"]):
        t.decompose()
    title = (soup.title.string or "").strip() if soup.title else ""
    text = re.sub(r"\n{2,}", "\n\n", soup.get_text("\n")).strip()
    return (title or urlparse(url).hostname), text


def fetch_drive(url):
    """Download a link-shared Google Drive file or a Google Doc/Sheet/Slide. Returns (name, bytes, ext)."""
    import requests
    host = (urlparse(url).hostname or "").lower()
    if host not in ("drive.google.com", "docs.google.com"):
        raise ValueError("That is not a Google Drive link.")
    m = re.search(r"/d/([A-Za-z0-9_-]+)", url) or re.search(r"[?&]id=([A-Za-z0-9_-]+)", url)
    if not m:
        raise ValueError("Couldn't find a file ID in that link. Folder links are not supported.")
    fid = m.group(1)

    ext = None
    if "/document/" in url:
        dl, ext = f"https://docs.google.com/document/d/{fid}/export?format=docx", "docx"
    elif "/spreadsheets/" in url:
        dl, ext = f"https://docs.google.com/spreadsheets/d/{fid}/export?format=xlsx", "xlsx"
    elif "/presentation/" in url:
        dl, ext = f"https://docs.google.com/presentation/d/{fid}/export/pptx", "pptx"
    else:
        dl = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"

    limit = MAX_TOTAL_MB * 1024 * 1024
    r = requests.get(dl, timeout=60, stream=True, headers={"User-Agent": "Mozilla/5.0"})
    if r.status_code in (401, 403, 404):
        raise ValueError("Drive denied access. Set sharing to “Anyone with the link”.")
    r.raise_for_status()
    ctype = r.headers.get("Content-Type", "")
    if ctype.startswith("text/html"):
        raise ValueError("Drive returned a sign-in page. Set sharing to “Anyone with the link”.")

    data = b""
    for chunk in r.iter_content(1 << 20):
        data += chunk
        if len(data) > limit:
            raise ValueError(f"File is larger than {MAX_TOTAL_MB} MB.")

    name = None
    cd = r.headers.get("Content-Disposition", "")
    fm = re.search(r"filename\*=UTF-8''([^;]+)", cd) or re.search(r'filename="?([^";]+)"?', cd)
    if fm:
        name = unquote(fm.group(1))
    if name and "." in name:
        ext = ext or name.rsplit(".", 1)[-1].lower()
    if not ext:
        ext = "pdf" if data[:4] == b"%PDF" else None
    if ext not in SUPPORTED_TYPES:
        raise ValueError("Unsupported Drive file type. Use PDF, Word, PowerPoint, Excel, text or an image.")
    base = (name.rsplit(".", 1)[0] if name else f"Drive file {fid[:6]}")
    return f"{base}.{ext}", data, ext


def file_ext(filename):
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #
def esc_md(s):
    return re.sub(r"([\\`*_{}\[\]()#+\-!|~<>])", r"\\\1", s)


def header():
    n = len(active_docs())
    label = f"{n} source{'s' if n != 1 else ''}"
    st.markdown(
        f"""<div class="topbar">
              <div class="logo">📚</div>
              <div><div class="ttl">{APP_TITLE}</div><div class="sub">Ask questions about your own documents</div></div>
              <div class="pill">{label}</div>
            </div>""",
        unsafe_allow_html=True,
    )


def empty_state(icon, title, text, button_label=None, target=SOURCES):
    st.markdown(
        f'<div class="empty"><div class="big">{icon}</div><b>{title}</b>{text}</div>',
        unsafe_allow_html=True,
    )
    if button_label:
        st.button(button_label, type="primary", width="stretch", on_click=go, args=(target,), key=f"empty_{title}")


def view_sources():
    ss = st.session_state
    for level, msg in ss.notices:
        getattr(st, level)(msg)
    ss.notices = []

    st.markdown('<div class="section-title">Add sources</div>', unsafe_allow_html=True)
    files = st.file_uploader(
        "Upload files", type=SUPPORTED_TYPES, accept_multiple_files=True,
        key=f"up_{ss.up_n}", label_visibility="collapsed",
    )
    st.caption(
        f"PDF, Word, PowerPoint, Excel, text and images (OCR). Up to {MAX_TOTAL_MB} MB in total. "
        "On a phone, tap Browse files and choose Drive from the picker to use files from Google Drive."
    )
    if files:
        process_items([(f.name, f.getvalue(), file_ext(f.name)) for f in files])

    with st.expander("➕ Google Drive, paste text or website / YouTube"):
        t1, t2, t3 = st.tabs(["Google Drive", "Paste text", "Website / YouTube"])
        with t1:
            st.caption(
                "Paste a Google Drive link. The file must be shared as “Anyone with the link”. "
                "Google Docs, Sheets and Slides work too. For private files, use Browse files above "
                "and pick Drive from the file picker."
            )
            durl = st.text_input("Drive link", key=f"dv_{ss.up_n}", placeholder="https://drive.google.com/file/d/…")
            if st.button("Add from Drive", key=f"da_{ss.up_n}", width="stretch") and durl.strip():
                try:
                    with st.spinner("Downloading from Drive…"):
                        dname, ddata, dext = fetch_drive(durl.strip())
                    process_items([(dname, ddata, dext)])
                except Exception as e:
                    st.error(f"Couldn't add that Drive file: {e}")
        with t2:
            title = st.text_input("Title (optional)", key=f"pt_{ss.up_n}")
            body = st.text_area("Text", height=140, key=f"pb_{ss.up_n}", placeholder="Paste notes, an article or anything else…")
            if st.button("Add text", key=f"pa_{ss.up_n}", width="stretch") and body.strip():
                process_items([(title.strip() or "Pasted text", body.encode("utf-8"), "paste")])
        with t3:
            url = st.text_input("Link", key=f"ul_{ss.up_n}", placeholder="https://… or https://www.youtube.com/watch?v=…")
            if st.button("Add link", key=f"ua_{ss.up_n}", width="stretch") and url.strip():
                clean_url = url.strip()
                is_yt = bool(extract_youtube_id(clean_url))
                try:
                    with st.spinner("Fetching transcript…" if is_yt else "Fetching page…"):
                        page_title, page_text = fetch_url(clean_url)
                    process_items([(page_title, page_text.encode("utf-8"), "youtube" if is_yt else "web")])
                except Exception as e:
                    st.error(f"Couldn't fetch that link: {e}")

    docs = list(ss.docs.values())
    st.markdown(f'<div class="section-title">Your sources <span class="count">{len(docs)}</span></div>', unsafe_allow_html=True)

    if not docs:
        empty_state("📥", "No sources yet", "Upload a file above to get started.")
        return

    for d in docs:
        with st.container(border=True):
            c1, c2 = st.columns([8, 1.3], vertical_alignment="center")
            icon = ICONS.get(d["kind"], "📄")
            d["active"] = c1.checkbox(f"{icon} {esc_md(d['name'])}", value=d["active"], key=f"act_{d['id']}")
            c2.button("✕", key=f"rm_{d['id']}", on_click=remove_doc, args=(d["id"],), help="Remove this source")
            st.caption(f"{len(d['chunks'])} passages · {fmt_size(d['size'])}")

    st.caption("Untick a source to leave it out of answers without removing it.")
    st.button(
        "💬 Chat with your sources", type="primary", width="stretch",
        on_click=go, args=(CHAT,), disabled=not active_docs(), key="to_chat",
    )


def render_citations(sources):
    if not sources:
        return
    with st.expander(f"Sources used ({len(sources)})"):
        for n, s in enumerate(sources, 1):
            st.markdown(f"**[{n}] {esc_md(s['source'])}** · {s['loc']}")
            snippet = s["text"][:260].replace("\n", " ")
            st.caption(snippet + ("…" if len(s["text"]) > 260 else ""))


def view_chat():
    ss = st.session_state
    has_sources = bool(active_docs())

    if not has_sources:
        empty_state("💬", "Add a source to start chatting", "Your answers will be based only on your own documents.",
                    "Add sources", SOURCES)
        return

    if ss.messages:
        st.button("Clear chat", key="clear_chat", on_click=lambda: ss.messages.clear())
    else:
        st.markdown('<div class="section-title">Try asking</div>', unsafe_allow_html=True)
        for q in ("Summarize these sources in a few sentences.",
                  "What are the main points I should remember?",
                  "Which dates, numbers or names are mentioned?"):
            st.button(q, on_click=ask, args=(q,), width="stretch", key=f"sug_{q}")

    for m in ss.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_citations(m.get("sources"))

    prompt = st.chat_input("Ask about your sources…") or ss.pop("pending", None)
    if not prompt:
        return

    history = list(ss.messages)
    ss.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        hits, text = [], ""
        try:
            with st.spinner("Searching your sources…"):
                hits = retrieve(prompt)
            text = st.write_stream(stream_answer(build_messages(prompt, history, hits)))
            render_citations(hits)
        except Exception as e:
            text = f"⚠️ {e}"
            st.error(str(e))
    ss.messages.append({"role": "assistant", "content": text, "sources": hits})


def view_studio():
    ss = st.session_state
    if not active_docs():
        empty_state("✨", "Nothing to work with yet", "Add a source, then generate summaries, FAQs and study guides.",
                    "Add sources", SOURCES)
        return

    st.markdown('<div class="section-title">Create from your sources</div>', unsafe_allow_html=True)
    labels = list(STUDIO_PROMPTS)
    run = None
    for i in range(0, len(labels), 2):
        cols = st.columns(2)
        for col, label in zip(cols, labels[i:i + 2]):
            if col.button(label, key=f"studio_{label}", width="stretch"):
                run = label

    if run:
        try:
            with st.spinner(f"Creating {run.split(' ', 1)[1].lower()}…"):
                ctx = sample_context()
                text = complete([
                    {"role": "system", "content": "You write from the provided SOURCES only. Do not invent facts. Use clean Markdown."},
                    {"role": "user", "content": f"SOURCES:\n{ctx}\n\nTASK: {STUDIO_PROMPTS[run]}"},
                ])
            ss.studio.insert(0, {"title": run, "text": text})
        except Exception as e:
            st.error(str(e))

    for i, o in enumerate(ss.studio):
        with st.expander(o["title"], expanded=(i == 0)):
            st.markdown(o["text"])
            st.download_button(
                "Download .md", o["text"], file_name=f"{o['title'].split(' ', 1)[1].lower().replace(' ', '-')}.md",
                key=f"dl_{i}",
            )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    inject_css()
    init_state()
    header()
    st.segmented_control("View", [SOURCES, CHAT, STUDIO], key="nav", label_visibility="collapsed")
    view = st.session_state.get("nav") or SOURCES
    if view == CHAT:
        view_chat()
    elif view == STUDIO:
        view_studio()
    else:
        view_sources()


main()
