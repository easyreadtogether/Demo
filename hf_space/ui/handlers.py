"""
Gradio event handlers.  Each function is called directly by a button click;
it calls the shared pipeline instance and returns values for Gradio outputs.
"""

import base64
import io
import logging
import tempfile
import zipfile

import gradio as gr

from core.pipeline import pipeline
from utils.docx_export import export_to_docx_bytes
from utils.markdown_export import export_to_markdown_bytes
from utils.storage import save_docx, save_markdown, save_audio_zip

logger = logging.getLogger(__name__)


# ── helpers ─────────────────────────────────────────────────────────────────

def _img_to_b64(path: str | None) -> str:
    if not path:
        return ""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception:
        return ""


def _sentence_row_html(sentence: str, img_b64: str, highlighted: bool, translation: str = "") -> str:
    badge = '<span class="badge">Key Point</span>' if highlighted else ""
    trans = f'<p style="color:#666;font-style:italic;margin-top:4px;">{translation}</p>' if translation else ""
    img   = f'<img src="data:image/png;base64,{img_b64}" alt="icon"/>' if img_b64 else '<div class="placeholder">—</div>'
    cls   = "sentence-row highlighted" if highlighted else "sentence-row"
    return f"""
    <div class="{cls}">
        <div class="icon-col">{img}</div>
        <div class="text-col">{badge}<p>{sentence}</p>{trans}</div>
    </div>"""


# ── Step 1: simplify ─────────────────────────────────────────────────────────

def on_simplify(text: str, context: str, terms: str, language: str):
    if not text.strip():
        return (
            gr.update(visible=True, value="Please enter some text."),
            gr.update(visible=False), [], {}, ""
        )
    try:
        result   = pipeline.simplify(text, context, terms, language if language != "None" else "")
        sentences = result["sentences"]
        title     = result["title"]

        df_rows = [
            [i + 1, s["sentence"], s["image_prompt"], s.get("highlighted", False), s.get("translated_sentence", "")]
            for i, s in enumerate(sentences)
        ]
        validation_md = (
            f"**Missing:** {result['validation'].get('missing_info','—')}\n\n"
            f"**Extra:** {result['validation'].get('extra_info','—')}\n\n"
            f"**Other:** {result['validation'].get('other_feedback','—')}"
        )
        return (
            gr.update(visible=False),          # error
            gr.update(visible=True),           # review section
            df_rows,                           # sentences_table data
            {"sentences": sentences, "title": title},  # session state
            validation_md,
        )
    except Exception as e:
        logger.error("Simplify error: %s", e, exc_info=True)
        return (gr.update(visible=True, value=str(e)), gr.update(visible=False), [], {}, "")


# ── Step 2: symbol search ────────────────────────────────────────────────────

def on_search_symbols(table_data, session: dict):
    sentences = _table_to_sentences(table_data, session)
    if not sentences:
        return gr.update(visible=True, value="No sentences found."), gr.update(visible=False), "", [], session

    try:
        request_id, results = pipeline.search_symbols(sentences)
        session = {**session, "request_id": request_id, "symbol_results": results}

        symbol_html = '<div class="results-container"><h3>Symbol Search Results</h3>'
        for r in results:
            b64 = _img_to_b64(r.get("symbol_image_path")) if r.get("symbol_found") else ""
            symbol_html += _sentence_row_html(r["sentence"], b64, r.get("highlighted", False), r.get("translated_sentence", ""))
        symbol_html += "</div>"

        ai_rows = [[i + 1, r["sentence"], r["image_prompt"]] for i, r in enumerate(results)]

        return (
            gr.update(visible=False),   # error
            gr.update(visible=True),    # symbols section
            symbol_html,
            ai_rows,
            session,
        )
    except Exception as e:
        logger.error("Symbol search error: %s", e, exc_info=True)
        return gr.update(visible=True, value=str(e)), gr.update(visible=False), "", [], session


# ── Step 3: AI icon generation ───────────────────────────────────────────────

def on_generate_icons(ai_table_data, session: dict):
    results = session.get("symbol_results", [])
    request_id = session.get("request_id", "")
    if not results:
        return gr.update(visible=True, value="Run symbol search first."), gr.update(visible=False), "", session

    # Merge user-edited AI prompts
    ai_prompts = _parse_ai_table(ai_table_data)
    sentences = [
        {**r, "ai_prompt": ai_prompts.get(i, r["image_prompt"])}
        for i, r in enumerate(results)
    ]

    try:
        icons = pipeline.generate_icons(request_id, sentences)
        session = {**session, "icons": icons}

        title  = session.get("title", "Easy Read Document")
        html   = f'<div class="results-container"><h2>{title}</h2>'
        for icon in icons:
            b64  = _img_to_b64(icon.get("image_path"))
            html += _sentence_row_html(icon["sentence"], b64, icon.get("highlighted", False), icon.get("translated_sentence", ""))
        html += "</div>"

        return (
            gr.update(visible=False),
            gr.update(visible=True),
            html,
            session,
        )
    except Exception as e:
        logger.error("Icon generation error: %s", e, exc_info=True)
        return gr.update(visible=True, value=str(e)), gr.update(visible=False), "", session


# ── Step 4: audio ────────────────────────────────────────────────────────────

def on_generate_audio(session: dict):
    icons = session.get("icons", [])
    if not icons:
        return gr.update(visible=True, value="Generate icons first."), gr.update(visible=False), session

    texts = [icon["sentence"] for icon in icons]
    try:
        audio_bytes_list = pipeline.synthesize(texts)
        session = {**session, "audio": audio_bytes_list}

        html = '<div class="results-container"><h3>Audio Playback</h3>'
        for icon, audio_bytes in zip(icons, audio_bytes_list):
            b64 = base64.b64encode(audio_bytes).decode()
            html += f"""
            <div class="sentence-row">
                <div class="text-col">
                    <p>{icon['sentence']}</p>
                    <audio controls src="data:audio/wav;base64,{b64}" style="width:100%;margin-top:6px;"></audio>
                </div>
            </div>"""
        html += "</div>"

        return gr.update(visible=False), gr.update(visible=True, value=html), session
    except Exception as e:
        logger.error("Audio error: %s", e, exc_info=True)
        return gr.update(visible=True, value=str(e)), gr.update(visible=False), session


# ── Exports ──────────────────────────────────────────────────────────────────

def on_export_docx(session: dict):
    icons = session.get("icons", [])
    if not icons:
        return None
    image_data = {}
    for icon in icons:
        path = icon.get("image_path")
        if path:
            try:
                with open(path, "rb") as f:
                    image_data[path.split("/")[-1]] = f.read()
            except Exception:
                pass
    data = export_to_docx_bytes(session.get("title", "Easy Read"), icons, image_data)
    return save_docx(data)


def on_export_markdown(session: dict):
    icons = session.get("icons", [])
    if not icons:
        return None
    data = export_to_markdown_bytes(session.get("title", "Easy Read"), icons)
    return save_markdown(data)


def on_export_audio_zip(session: dict):
    audio_list = session.get("audio", [])
    if not audio_list:
        return None
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, audio_bytes in enumerate(audio_list):
            zf.writestr(f"sentence_{i+1:03d}.wav", audio_bytes)
    return save_audio_zip(buf.getvalue())


def on_reset():
    return (
        "", "", "",              # text, context, terms inputs
        "None",                  # language dropdown
        gr.update(visible=False),  # error
        gr.update(visible=False),  # review section
        gr.update(visible=False),  # symbols section
        gr.update(visible=False),  # results section
        [],                      # sentences table
        {},                      # session state
    )


# ── internal helpers ─────────────────────────────────────────────────────────

def _table_to_sentences(table_data, session: dict) -> list[dict]:
    base = session.get("sentences", [])
    rows = _extract_rows(table_data)
    if not rows:
        return base
    out = []
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) < 4:
            continue
        translated = row[4] if len(row) > 4 else None
        base_s = base[i] if i < len(base) else {}
        out.append({
            **base_s,
            "sentence":           str(row[1]),
            "image_prompt":       str(row[2]),
            "highlighted":        bool(row[3]),
            "translated_sentence": str(translated) if translated else None,
        })
    return out


def _parse_ai_table(table_data) -> dict[int, str]:
    rows = _extract_rows(table_data)
    return {int(row[0]) - 1: str(row[2]) for row in rows if isinstance(row, (list, tuple)) and len(row) >= 3}


def _extract_rows(table_data) -> list:
    if hasattr(table_data, "values"):
        return table_data.values.tolist()
    if isinstance(table_data, dict) and "data" in table_data:
        return table_data["data"]
    if isinstance(table_data, list):
        return table_data
    return []
