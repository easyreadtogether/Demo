"""
Gradio UI for the EasyRead pipeline.

Walks a document through simplify -> validate -> revise -> illustrate -> speak,
against the providers in ``src/services`` via ``controller.Controller``.

Run locally:
    python app.py
"""

import base64
import html
import logging
import os
import re
import tempfile
from pathlib import Path

import gradio as gr

from controller import Controller
from src.utils.export import export_to_docx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
ICON_DIR = BASE_DIR / "src" / "temp"
ICON_DIR.mkdir(parents=True, exist_ok=True)

LLM_CHOICES = ["hf", "llama", "gemini", "bedrock"]
# Translation engine: 'Automatic' routes by target language; 'Gemini' uses Gemini
# for everything (except KSL gloss, which only NLLB can produce).
TRANSLATION_ENGINES = ["Automatic", "Gemini"]

LANGUAGES = {
    "None (keep original)": "",
    "Swahili": "sw",
    "Luo": "luo",
    "Kenyan Sign Language gloss": "ksl",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
}

# Per-language routing (matches the Phase II report): the local NLLB-200 fine-tune
# handles Swahili and Luo; Google Translate handles French/Spanish/German. KSL
# gloss is NLLB-only.
_NLLB_ROUTED = {"sw", "swa", "luo"}


def resolve_translation_provider(engine: str, code: str) -> str:
    """Choose the translation backend for a target language code."""
    code = (code or "").lower()
    if not code:
        return "google"  # no translation requested; provider is unused
    if code == "ksl":
        return "nllb"  # only NLLB produces sign-language gloss
    if engine == "Gemini":
        return "gemini"  # Gemini alternative for all other languages
    return "nllb" if code in _NLLB_ROUTED else "google"

VOICES = ["af_heart", "af_bella", "am_michael", "bf_lily", "bm_george"]

UPLOAD_TYPES = [".txt", ".md", ".markdown", ".docx", ".pdf"]

SAMPLE_TEXT = """\
## Employment for Refugees

The ministers have agreed to a set of commitments aimed at expanding access to
decent work for refugees, returnees and the communities that host them. States
will operationalise the regional plan of action, ensure that national
development planning reflects the needs of these populations, and facilitate
access to quality education and sustainable livelihoods.
"""

# Controllers are cached per provider pair: constructing one builds the LLM
# client eagerly, and the Bedrock/Gemini clients are reusable across requests.
_controllers: dict[tuple[str, str], Controller] = {}
_tts = None


def get_controller(llm_provider: str, translation_provider: str) -> Controller:
    key = (llm_provider, translation_provider)
    if key not in _controllers:
        _controllers[key] = Controller(
            llm_provider=llm_provider,
            translation_provider=translation_provider,
        )
    return _controllers[key]


def get_tts():
    global _tts
    if _tts is None:
        from src.services.kokoro_tts import KokoroTTS

        _tts = KokoroTTS()
    return _tts


def read_upload(file_path: str | None) -> str:
    """Extract plain text from an uploaded .txt/.md/.docx/.pdf document."""
    if not file_path:
        return gr.update()
    path = Path(file_path)
    ext = path.suffix.lower()

    try:
        if ext in (".txt", ".md", ".markdown"):
            return path.read_text(encoding="utf-8", errors="ignore")
        if ext == ".docx":
            from docx import Document

            doc = Document(str(path))
            return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if ext == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages)
    except Exception as exc:
        logger.exception("Failed to read upload %s", path)
        raise gr.Error(f"Could not read '{path.name}': {exc}")

    raise gr.Error(f"Unsupported file type '{ext}'. Upload a .txt, .md, .docx or .pdf.")


TABLE_HEADERS = ["Sentence", "Image query", "Highlight"]


def table_data(sentences: list[dict]) -> list[list]:
    """Project sentences into editable rows: [sentence, image_prompt, highlighted]."""
    return [
        [s.get("sentence", ""), s.get("image_prompt", ""), bool(s.get("highlighted", False))]
        for s in (sentences or [])
    ]


def sync_table(state: dict, rows) -> dict:
    """Fold the user's table edits back into state['sentences'].

    Downstream steps call this first so they always act on the edited text,
    without depending on a change event having fired. Existing per-sentence
    fields (e.g. image_path) are preserved positionally.
    """
    # gr.Dataframe(type="array") yields a list of rows; guard other shapes.
    if rows is None:
        return state
    if hasattr(rows, "values"):  # a pandas DataFrame slipped through
        rows = rows.values.tolist()

    old = state.get("sentences", [])
    merged = []
    for i, row in enumerate(rows):
        if not row or not str(row[0]).strip():
            continue  # skip blank rows the user may have left behind
        sent = dict(old[i]) if i < len(old) else {}
        sent["sentence"] = str(row[0]).strip()
        sent["image_prompt"] = str(row[1]).strip() if len(row) > 1 and row[1] is not None else ""
        sent["highlighted"] = bool(row[2]) if len(row) > 2 else False
        merged.append(sent)
    state["sentences"] = merged
    return state


def icon_disk_path(image_path: str | None) -> Path | None:
    """Map a Controller image_path ("icons/<request_id>/<file>.png") onto disk."""
    if not image_path:
        return None
    parts = Path(image_path).parts
    if len(parts) < 3:
        return None
    candidate = ICON_DIR / parts[1] / parts[2]
    return candidate if candidate.exists() else None


def render_sentences(state: dict) -> str:
    """Render the current sentences as an Easy Read preview."""
    sentences = state.get("sentences") or []
    if not sentences:
        return "<p><em>No sentences yet — add text above and press <strong>Simplify</strong>.</em></p>"

    rows = []
    for item in sentences:
        text = html.escape(item.get("sentence", ""))
        translated = html.escape(item.get("translated_sentence", "") or "")
        prompt = html.escape(item.get("image_prompt", ""))
        highlighted = item.get("highlighted", False)

        disk = icon_disk_path(item.get("image_path") or item.get("symbol_image_path"))
        if disk:
            encoded = base64.b64encode(disk.read_bytes()).decode()
            icon = f'<img src="data:image/png;base64,{encoded}" style="width:96px;height:96px;object-fit:contain;">'
        else:
            icon = (
                '<div style="width:96px;height:96px;display:flex;align-items:center;'
                'justify-content:center;border:1px dashed #bbb;border-radius:8px;'
                f'font-size:11px;color:#888;text-align:center;padding:4px;">{prompt}</div>'
            )

        weight = "font-weight:700;color:#0066cc;" if highlighted else ""
        translation_html = (
            f'<div style="font-size:15px;color:#666;margin-top:6px;">{translated}</div>'
            if translated
            else ""
        )

        rows.append(
            '<div style="display:flex;gap:16px;align-items:center;padding:14px;'
            'border:1px solid #e5e5e5;border-radius:10px;margin-bottom:10px;">'
            f"{icon}"
            f'<div><div style="font-size:19px;line-height:1.5;{weight}">{text}</div>'
            f"{translation_html}</div>"
            "</div>"
        )

    title = html.escape(state.get("title", "Easy Read"))
    return f'<h2 style="margin-bottom:14px;">{title}</h2>' + "".join(rows)


def step_simplify(text, llm_provider, translation_engine, language_label):
    if not text or not text.strip():
        raise gr.Error("Add some text — upload a document or paste it above.")

    target_language = LANGUAGES.get(language_label, "")
    provider = resolve_translation_provider(translation_engine, target_language)

    controller = get_controller(llm_provider, provider)
    result = controller.simplify_text(text, target_language=target_language or None)
    if "error" in result:
        raise gr.Error(f"The model did not return valid JSON: {result['error']}")

    state = {
        "title": result.get("title", "Easy Read"),
        "sentences": result.get("simplified_sentences", []),
        "original": text,
        "language": target_language,
        "translation_engine": translation_engine,
        "request_id": None,
        "feedback": "",
    }
    # Populate the editable table; clear any stale illustrated preview/feedback,
    # reveal the review and export steps, hide the empty hint, and hide the
    # generate button until symbols have been searched for this document.
    return (
        state,
        table_data(state["sentences"]),
        "",
        gr.update(visible=True),
        render_sentences({}),
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
    )


def step_validate(state, rows, llm_provider, translation_engine):
    state = sync_table(state, rows)
    if not state.get("sentences"):
        raise gr.Error("Run Simplify first.")

    provider = resolve_translation_provider(translation_engine, state.get("language", ""))
    controller = get_controller(llm_provider, provider)
    result = controller.validate_text(state["original"], state["sentences"])
    if "error" in result:
        raise gr.Error(f"Validation did not return valid JSON: {result['error']}")

    feedback = result.get("feedback") or result.get("missing_info") or ""
    if isinstance(feedback, list):
        feedback = "\n".join(str(f) for f in feedback)

    state["feedback"] = feedback
    complete = result.get("is_complete", False)

    banner = (
        "**The Easy Read version looks complete and accurate.**"
        if complete
        else "**The validator found gaps.** Review the feedback, then run Revise."
    )
    detail = f"\n\n{feedback}" if feedback else ""
    return state, banner + detail


def step_revise(state, rows, llm_provider, translation_engine):
    state = sync_table(state, rows)
    if not state.get("feedback"):
        raise gr.Error("Run Validate first — Revise consumes its feedback.")

    provider = resolve_translation_provider(translation_engine, state.get("language", ""))
    controller = get_controller(llm_provider, provider)
    result = controller.revise_text(
        original_text=state["original"],
        easy_read_sentences=state["sentences"],
        feedback=state["feedback"],
        target_language=state.get("language") or None,
    )
    if "error" in result:
        raise gr.Error(f"Revision did not return valid JSON: {result['error']}")

    revised = result.get("revised_sentences")
    if revised:
        state["sentences"] = revised
    # Refresh the editable table with the revised sentences.
    return state, table_data(state["sentences"])


def _missing(sentences: list[dict]) -> list[dict]:
    """Sentences that don't yet have a usable icon on disk."""
    return [s for s in sentences if not icon_disk_path(s.get("image_path"))]


def _generate_button_update(sentences: list[dict]):
    """Reveal the generate step after a search, labelled with how many gaps remain.

    Shown even at zero gaps so 'search then generate' reads as two clear steps.
    """
    n = len(_missing(sentences))
    label = (
        f"Generate images for {n} missing icon(s)"
        if n
        else "Generate images for missing icons"
    )
    return gr.update(visible=True, value=label)


def step_find_symbols(state, rows, llm_provider, translation_engine, symbolset):
    state = sync_table(state, rows)
    if not state.get("sentences"):
        raise gr.Error("Run Simplify first.")

    provider = resolve_translation_provider(translation_engine, state.get("language", ""))
    controller = get_controller(llm_provider, provider)
    result = controller.search_symbols(state["sentences"], symbolset=symbolset)
    state["request_id"] = result["request_id"]
    for sentence, found in zip(state["sentences"], result["results"]):
        sentence["image_path"] = found.get("symbol_image_path")

    # Offer AI generation for whatever symbol search couldn't match.
    return state, render_sentences(state), _generate_button_update(state["sentences"])


def step_generate_missing(state, rows, llm_provider, translation_engine):
    state = sync_table(state, rows)
    if not state.get("sentences"):
        raise gr.Error("Run Simplify first.")

    misses = _missing(state["sentences"])
    if not misses:
        gr.Info("Every sentence already has a symbol — nothing to generate.")
        return state, render_sentences(state), _generate_button_update(state["sentences"])

    provider = resolve_translation_provider(translation_engine, state.get("language", ""))
    controller = get_controller(llm_provider, provider)
    # Generation only — no symbol lookup (Find symbols is the separate search
    # step). Uses the current, table-synced prompt for each missing sentence.
    controller.generate_icons(misses, use_global_symbols=False)

    return state, render_sentences(state), _generate_button_update(state["sentences"])


def step_speak(state, rows, voice, speed):
    state = sync_table(state, rows)
    if not state.get("sentences"):
        raise gr.Error("Run Simplify first.")

    script = ". ".join(s.get("sentence", "").strip() for s in state["sentences"])
    buffer = get_tts().synthesize(script, speaker=voice, speed=speed)
    if buffer is None:
        raise gr.Error("Speech synthesis failed — check the Space logs.")

    # Write under a readable name so the downloaded file isn't called tmpXXXX.wav.
    safe_title = re.sub(r"[^A-Za-z0-9._-]+", "_", state.get("title") or "easyread").strip("_")
    out_dir = Path(tempfile.mkdtemp(prefix="easyread_audio_"))
    out_path = out_dir / f"{safe_title or 'easyread'}.wav"
    out_path.write_bytes(buffer.read())

    # Same file drives the inline player and the download.
    return str(out_path), str(out_path)


def step_export(state, rows):
    state = sync_table(state, rows)
    if not state.get("sentences"):
        raise gr.Error("Run Simplify first.")

    image_data = {}
    for item in state["sentences"]:
        disk = icon_disk_path(item.get("image_path"))
        if disk:
            image_data[disk.name] = disk.read_bytes()

    path = export_to_docx(
        title=state.get("title", "Easy Read"),
        sentences=state["sentences"],
        image_data=image_data,
    )
    return path


with gr.Blocks(title="GenAI for Easy Read") as demo:
    state = gr.State({})

    gr.Markdown(
        "# GenAI for Easy Read: Open-Source Multimodal Solution\n"
        "Convert documents into accessible Easy Read formats with simplified "
        "text and supported symbols."
    )

    # ---- Step 1: input ------------------------------------------------ #
    gr.Markdown("## Step 1: Input Document or Text")
    with gr.Row():
        with gr.Column(scale=1):
            upload = gr.File(
                label="Upload Document",
                file_types=UPLOAD_TYPES,
                file_count="single",
                type="filepath",
            )
            gr.Markdown(
                "<span style='color:#888;font-size:13px;'>Supports .txt, .md, "
                ".docx and .pdf — the text is loaded into the box on the right.</span>"
            )
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="Or Paste Text Here",
                placeholder="Enter your text here…",
                value=SAMPLE_TEXT,
                lines=10,
            )

    with gr.Row():
        llm_provider = gr.Dropdown(
            LLM_CHOICES,
            value="hf",
            label="LLM",
            info="'hf' runs Llama via Hugging Face Inference (needs HF_TOKEN). "
            "'llama'/'bedrock' use AWS; 'gemini' uses a Google key.",
        )
        translation_engine = gr.Dropdown(
            TRANSLATION_ENGINES,
            value="Automatic",
            label="Translation engine",
            info="Automatic routes by language: NLLB for Swahili/Luo/KSL, Google "
            "for French/Spanish/German. Gemini translates all languages.",
        )
        language = gr.Dropdown(
            list(LANGUAGES), value="None (keep original)", label="Translate into"
        )

    simplify_btn = gr.Button("Simplify", variant="primary", size="lg")

    # ---- Step 2: review & edit ---------------------------------------- #
    gr.Markdown("## Step 2: Review and Edit Easy Read")
    with gr.Group(visible=False) as review_group:
        gr.Markdown(
            "Edit any sentence, image query or highlight flag directly in the "
            "table below, then Validate, Revise or move on to symbols."
        )
        table = gr.Dataframe(
            headers=TABLE_HEADERS,
            datatype=["str", "str", "bool"],
            column_count=(3, "fixed"),
            row_count=(1, "dynamic"),
            type="array",
            interactive=True,
            wrap=True,
            label="Easy Read sentences",
        )
        with gr.Row():
            validate_btn = gr.Button("Validate")
            revise_btn = gr.Button("Revise")
        feedback_out = gr.Markdown()
    empty_hint = gr.Markdown(
        "*No sentences yet — add text above and press **Simplify**.*"
    )

    # ---- Step 3: symbols & icons -------------------------------------- #
    gr.Markdown("## Step 3: Symbols and Icons")
    with gr.Row():
        symbolset = gr.Dropdown(
            ["arasaac", "mulberry", "sclera"], value="arasaac", label="Symbol set"
        )
    illustrate_btn = gr.Button("Find symbols")
    preview = gr.HTML(
        "<p><em>Run <strong>Find symbols</strong> to see sentences with "
        "their icons.</em></p>"
    )
    # Appears only when symbol search leaves gaps, so generation stays a
    # deliberate opt-in (it's slow on a CPU Space).
    generate_missing_btn = gr.Button(
        "Generate images for missing icons", variant="secondary", visible=False
    )
    gr.Markdown(
        "<span style='color:#888;font-size:13px;'>Image generation runs the LoRA "
        "model on the CPU Space — expect a few minutes per missing icon.</span>"
    )

    # ---- Read aloud --------------------------------------------------- #
    gr.Markdown("## Read Aloud")
    with gr.Row():
        voice = gr.Dropdown(VOICES, value="af_heart", label="Voice")
        speed = gr.Slider(0.5, 1.5, value=0.9, step=0.05, label="Speed")
    speak_btn = gr.Button("Read aloud")
    audio_out = gr.Audio(label="Audio", type="filepath")
    audio_file_out = gr.File(label="Download audio (.wav)")

    # ---- Step 4: export (final step) ---------------------------------- #
    gr.Markdown("## Step 4: Export to Word")
    with gr.Group(visible=False) as export_group:
        gr.Markdown(
            "The final step: download the reviewed Easy Read document — sentences "
            "with their icons — as a Word (.docx) file."
        )
        export_btn = gr.Button("Export to Word (.docx)", variant="primary")
        file_out = gr.File(label="Easy Read document")

    # ---- wiring ------------------------------------------------------- #
    upload.upload(read_upload, inputs=[upload], outputs=[text_input])
    simplify_btn.click(
        step_simplify,
        inputs=[text_input, llm_provider, translation_engine, language],
        outputs=[state, table, feedback_out, review_group, preview, empty_hint,
                 export_group, generate_missing_btn],
        scroll_to_output=True,
    )
    validate_btn.click(
        step_validate,
        inputs=[state, table, llm_provider, translation_engine],
        outputs=[state, feedback_out],
    )
    revise_btn.click(
        step_revise,
        inputs=[state, table, llm_provider, translation_engine],
        outputs=[state, table],
    )
    illustrate_btn.click(
        step_find_symbols,
        inputs=[state, table, llm_provider, translation_engine, symbolset],
        outputs=[state, preview, generate_missing_btn],
        # Auto-scroll to the results so they aren't lost below the fold.
        scroll_to_output=True,
    )
    generate_missing_btn.click(
        step_generate_missing,
        inputs=[state, table, llm_provider, translation_engine],
        outputs=[state, preview, generate_missing_btn],
        scroll_to_output=True,
    )
    speak_btn.click(
        step_speak,
        inputs=[state, table, voice, speed],
        outputs=[audio_out, audio_file_out],
    )
    export_btn.click(step_export, inputs=[state, table], outputs=[file_out])


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", 7860)),
        allowed_paths=[str(ICON_DIR)],
        theme=gr.themes.Soft(),
    )
