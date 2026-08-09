"""Generate the EasyRead technical documentation .docx with embedded diagrams.

Regenerate with:  <venv-with-python-docx>/bin/python build_doc.py
Diagrams are rendered from the .dot files with:  dot -Tpng -Gdpi=150 X.dot -o img/X.png
"""
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "img")
OUT = os.path.join(HERE, "..", "EasyRead_Technical_Documentation.docx")

BLUE = RGBColor(0x2C, 0x4A, 0x80)
GREY = RGBColor(0x66, 0x66, 0x66)

doc = Document()

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)
for lvl, sz in [("Heading 1", 17), ("Heading 2", 13.5), ("Heading 3", 11.5)]:
    st = doc.styles[lvl]
    st.font.color.rgb = BLUE
    st.font.size = Pt(sz)

fig_n = [0]


def h1(t): doc.add_heading(t, level=1)
def h2(t): doc.add_heading(t, level=2)
def h3(t): doc.add_heading(t, level=3)


def para(t, italic=False, size=None):
    p = doc.add_paragraph()
    r = p.add_run(t)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    return p


def bullet(t, sub=False):
    p = doc.add_paragraph(style="List Bullet 2" if sub else "List Bullet")
    p.add_run(t)
    return p


def figure(name, width_in, caption):
    fig_n[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(os.path.join(IMG, name), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(f"Figure {fig_n[0]}. {caption}")
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = GREY


def table(headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    try:
        t.style = "Light Grid Accent 1"
    except KeyError:
        t.style = "Table Grid"
    for i, htext in enumerate(headers):
        t.rows[0].cells[i].paragraphs[0].add_run(htext).bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    doc.add_paragraph()
    return t


# ---------------------------------------------------------------- Title
title = doc.add_paragraph(); title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title.add_run("EasyRead"); r.bold = True; r.font.size = Pt(30); r.font.color.rgb = BLUE
sub = doc.add_paragraph(); sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub.add_run("Technical Documentation"); r.font.size = Pt(16); r.font.color.rgb = GREY
meta = doc.add_paragraph(); meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = meta.add_run("AI-assisted Easy Read conversion — Hugging Face Spaces deployment\nRevision: July 2026")
r.font.size = Pt(10.5); r.font.color.rgb = GREY
doc.add_paragraph()
doc.core_properties.title = "EasyRead Technical Documentation"
doc.core_properties.author = "EasyReadTogether"

# ---------------------------------------------------------------- Contents
h2("Contents")
for s in [
    "1. Overview", "2. System Architecture", "3. Processing Pipeline",
    "4. AI Models and Providers", "5. Symbol Search and Icon Generation",
    "6. Text-to-Speech and Export", "7. User Interface", "8. Deployment",
    "9. Configuration Reference", "10. Known Limitations and Future Work",
]:
    doc.add_paragraph(s, style="List Bullet")
doc.add_page_break()

# ---------------------------------------------------------------- 1 Overview
h1("1. Overview")
para(
    "EasyRead converts complex documents — policy briefs, health leaflets, "
    "government forms — into accessible Easy Read content: short one-idea "
    "sentences, each paired with a supporting pictogram, with optional translation "
    "and spoken audio. It is built for people with cognitive disabilities, low "
    "literacy, or limited language proficiency."
)
para(
    "The platform chains large-language-model inference, neural machine "
    "translation, symbol retrieval, diffusion-based image synthesis, and neural "
    "text-to-speech into a single pipeline behind a provider-agnostic interface: "
    "any AI component can be swapped without changing the surrounding product "
    "logic. This document describes the system as deployed to Hugging Face Spaces."
)
h3("Key characteristics")
bullet("Four-step user workflow: input → review & edit → symbols & icons → export.")
bullet("Provider-agnostic controller: the LLM, translation, symbol, icon and audio backends are interchangeable drivers.")
bullet("Runs on Hugging Face Spaces (Gradio SDK, Python 3.12), deployed keylessly from GitHub Actions via a Trusted Publisher.")
bullet("Default LLM runs Llama 3.3 70B through Hugging Face Inference Providers, so the Space needs only a single Hugging Face token.")

# ---------------------------------------------------------------- 2 Architecture
h1("2. System Architecture")
para(
    "The system is organised around a single Controller class that coordinates the "
    "whole pipeline. Every AI model and external service is reached through the "
    "Controller via a thin driver wrapper exposing a uniform interface, so a "
    "provider can be replaced without touching pipeline logic. The Gradio user "
    "interface calls the Controller directly as a Python function — there is no "
    "intermediate HTTP layer."
)
figure("architecture.png", 6.3,
       "Component architecture. The UI calls the Controller directly; each capability is a swappable driver, some backed by remote APIs and some by models loaded locally in the container.")
h3("Driver interface")
para(
    "LLM drivers expose generate_text(prompt) -> str. Translation drivers expose "
    "translate(text, target_language) -> str. Adding a provider means implementing "
    "that one method and registering it in the Controller's factory — no other "
    "code changes. Heavy or credential-bound collaborators (icon generator, "
    "translators, TTS) are loaded lazily on first use so constructing the "
    "Controller stays cheap and side-effect free."
)

# ---------------------------------------------------------------- 3 Pipeline
h1("3. Processing Pipeline")
para(
    "Processing runs as a sequence of user-triggered steps. The user reviews and "
    "can edit the output of each step before moving on. Per-request artefacts "
    "(downloaded symbols, generated icons) are written to a unique directory under "
    "src/temp/ so concurrent requests never collide."
)
figure("pipeline.png", 2.7,
       "The processing pipeline. Solid steps are core; dashed steps are optional or on-demand. Validate and Revise form a review loop around the simplified text.")
h2("3.1 Simplify → Validate → Revise")
para(
    "Simplification is a three-stage loop driven by the same LLM in three distinct "
    "roles. Simplify converts the source into a JSON list of Easy Read sentences, "
    "each under twenty words, with a short image query and a highlight flag. "
    "Validate critically compares those sentences against the original and reports "
    "what is missing, inaccurate, or added. Revise takes the original, the current "
    "sentences and the validation feedback and returns a corrected list."
)
para(
    "This separation is deliberate: single-pass instruction-following models tend "
    "to produce fluent output that quietly omits detail. Prompting the model three "
    "times with different roles catches a measurable share of those omissions — "
    "important for health and legal content where accuracy is not negotiable. "
    "Prompts live in src/prompts/*.yaml so they can be tuned without code changes, "
    "and generation uses a low temperature (0.2) for consistent structured output."
)
para(
    "LLMs occasionally wrap JSON in markdown code fences; the Controller strips "
    "those before parsing, and reports a structured error rather than crashing if "
    "the response is still unparseable."
)
h2("3.2 Translation")
para(
    "Translation is optional and runs only when the user selects a target language "
    "(the default is to keep the original text). The translation backend is chosen "
    "automatically from the target language: the local NLLB-200 fine-tune handles "
    "Swahili and Luo, Google Translate handles French, Spanish and German, and "
    "Kenyan Sign Language gloss is produced by NLLB, which is the only backend that "
    "can generate it. A 'Gemini' engine option overrides this and translates all "
    "languages through Gemini (except KSL gloss, which stays on NLLB)."
)
para(
    "When a language is requested, each simplified sentence is translated "
    "immediately after the simplification loop and carried alongside the original "
    "through the rest of the pipeline. Because the backend is derived from the "
    "language, every language/engine combination is valid by construction."
)

h2("3.3 Inside the NLLB backend")
para(
    "The local translation backend is EzekielMW/LuoKslGloss — a sequence-to-"
    "sequence fine-tune of Meta's NLLB-200 (No Language Left Behind) that shares "
    "the facebook/nllb-200-1.3B tokenizer and specialises the ~1.3B-parameter "
    "model for Swahili, Luo and Kenyan Sign Language gloss. It runs locally in the "
    "container, loads lazily on first use (so constructing the driver is cheap), "
    "and auto-detects the device; on a CPU-only Space it is noticeably slow to load "
    "and run."
)
para(
    "NLLB identifies languages with FLORES-200 codes. The driver maps its short "
    "codes onto those ids — Swahili to swh_Latn, Luo to luo_Latn, English (the "
    "source) to eng_Latn — and repurposes the Acehnese slot (ace_Latn) to carry "
    "Kenyan Sign Language gloss, which the fine-tune was trained into. ISO 639-1 "
    "aliases such as \"sw\" and \"en\" are also accepted. Because the fine-tune was "
    "trained against the short codes, the tokenizer is patched so each short code "
    "resolves to its FLORES id; without the patch the code would resolve to the "
    "unknown-token id and generation would target the wrong language."
)
para(
    "NLLB is multilingual, so the output language has to be specified rather than "
    "inferred. Each call tokenizes the lower-cased sentence, overrides the first "
    "input token with the source-language id, and sets the decoder's "
    "forced_bos_token_id to the target-language id — hard-wiring the output "
    "language. This is the critical detail: NLLB's default behaviour infers the "
    "target from the input, which misfires on short sentences or closely related "
    "languages. Generation uses beam search (five beams) with a 100-token cap."
)
figure("nllb.png", 4.3,
       "NLLB language control. The source language is written into the first input token and the target language is forced as the decoder's beginning-of-sequence token, so the output language is set explicitly rather than inferred.")
para(
    "The English-first ordering compounds this reliability: because translation "
    "runs only after simplification, the model receives short, plain, "
    "grammatically simple sentences instead of the original dense prose, which are "
    "far easier to translate accurately. If a translation fails for any reason the "
    "driver returns the original text rather than raising, so a single bad sentence "
    "never breaks the pipeline. The model and tokenizer can be overridden with the "
    "NLLB_MODEL_ID and NLLB_TOKENIZER_ID environment variables."
)

# ---------------------------------------------------------------- 4 Models
h1("4. AI Models and Providers")
para("Two capabilities have multiple interchangeable providers, selected at run time from the UI.")
h2("4.1 Language model")
table(
    ["Provider", "Model", "Backend", "Credential"],
    [
        ["hf  (default)", "meta-llama/Llama-3.3-70B-Instruct", "HF Inference Providers", "HF_TOKEN"],
        ["llama", "meta.llama3-70b-instruct-v1:0", "AWS Bedrock (invoke_model)", "AWS keys"],
        ["bedrock", "meta.llama3-3-70b-instruct-v1:0", "AWS Bedrock (Converse API)", "AWS keys"],
        ["gemini", "gemini-3-flash-preview", "Google GenAI", "GEMINI_API_KEY"],
    ],
)
para(
    "The default 'hf' provider was chosen for the Hugging Face deployment: it runs "
    "a Llama model through HF's serverless Inference Providers, so the Space needs "
    "only one Hugging Face token and no cloud-vendor credentials.", italic=True, size=10)
h2("4.2 Translation")
para("Under the Automatic engine, the backend is selected from the target language:")
table(
    ["Backend", "Model / service", "Auto-routed languages"],
    [
        ["nllb", "EzekielMW/LuoKslGloss (tokenizer facebook/nllb-200-1.3B)", "Swahili, Luo, KSL gloss (local)"],
        ["google", "Google Translate (deep-translator)", "French, Spanish, German"],
        ["gemini", "gemini-3-flash-preview", "All languages (when the Gemini engine is chosen)"],
    ],
)
para(
    "NLLB is the only backend that can produce Kenyan Sign Language gloss, so KSL "
    "always routes to it regardless of the selected engine.", italic=True, size=10)
h2("4.3 Media models")
table(
    ["Capability", "Model", "Location"],
    [
        ["Symbol retrieval", "Global Symbols API (ARASAAC set)", "Remote API"],
        ["Icon generation", "Stable Diffusion 1.5 + EasyRead LoRA (token 'sks')", "Local (in-container)"],
        ["Text-to-speech", "Kokoro-82M (hexgrad/Kokoro-82M)", "Local (in-container)"],
    ],
)

# ---------------------------------------------------------------- 5 Symbols
h1("5. Symbol Search and Icon Generation")
para(
    "Illustration is a two-step, symbol-first process. Because professionally "
    "designed AAC pictograms are clearer than generated images and far cheaper to "
    "fetch, the system always tries Global Symbols before generating anything."
)
h2("5.1 Symbol search with concrete-word fallback")
para(
    "Global Symbols does keyword matching, so an LLM's multi-word image prompt "
    "(\"Winner trophy\") rarely matches a label directly. Search therefore tries the "
    "full phrase first, then the prompt's individual concrete words, longest first. "
    "Generic words (\"marks\", \"steps\", \"results\") are deliberately excluded: a "
    "symbol found only through one of them is a weak, misleading match (\"marks\" "
    "returns a scale), so the sentence is treated as an unresolved gap instead."
)
figure("symbols.png", 3.8,
       "Symbol resolution. A sentence resolves via the full phrase or a concrete word; a generic-word-only match is treated as a gap and offered for generation.")
h2("5.2 On-demand icon generation")
para(
    "After a search, the interface reports how many sentences remain unresolved and "
    "offers a separate Generate step. It runs the EasyRead LoRA on Stable Diffusion "
    "1.5 to synthesise a 256×256 pictogram for each gap, using the sentence's "
    "current (possibly user-edited) prompt. Generation is opt-in because it is slow "
    "on a CPU Space; the base model and LoRA source are configurable via "
    "ICON_BASE_MODEL and ICON_LORA_MODEL_ID, defaulting to the mirror "
    "stable-diffusion-v1-5/stable-diffusion-v1-5 and the adapter bundled in "
    "src/weights/."
)

# ---------------------------------------------------------------- 6 TTS/export
h1("6. Text-to-Speech and Export")
h2("6.1 Read aloud")
para(
    "The Read Aloud step synthesises the full document with Kokoro-82M and returns "
    "a 24 kHz WAV, exposed both as an inline player and as a download named after "
    "the document title. The speaker voice and speaking rate are selectable; the "
    "first character of a Kokoro voice name selects its language pipeline."
)
h2("6.2 Export to Word")
para(
    "The final step exports the reviewed Easy Read document to a Microsoft Word "
    ".docx file: a two-column layout pairing each sentence with its icon, with key "
    "sentences highlighted. Icons are embedded from whichever source resolved them "
    "— retrieved symbol or generated image — so both are treated identically."
)

# ---------------------------------------------------------------- 7 UI
h1("7. User Interface")
para(
    "The frontend is a Gradio application organised as a stepped workflow. It "
    "manages per-session state (title, sentences, symbol results, generated icons, "
    "audio) using Gradio's per-session State, so concurrent browser sessions do not "
    "interfere."
)
bullet("Step 1 — Input: upload a .txt/.md/.docx/.pdf document or paste text; choose the LLM, translation engine and target language.")
bullet("Step 2 — Review & edit: simplified sentences appear in an editable table (sentence, image query, highlight). Validate and Revise refine them; every downstream step reads the edited table.")
bullet("Step 3 — Symbols & icons: Find symbols searches Global Symbols; a Generate step then fills any remaining gaps on demand.")
bullet("Read aloud: synthesise and download narration.")
bullet("Step 4 — Export: download the finished document as Word.")

# ---------------------------------------------------------------- 8 Deployment
h1("8. Deployment")
para(
    "A public demo runs on Hugging Face Spaces using the Gradio SDK on Python 3.12. "
    "Deployment is keyless: on every push to the hugging_face branch, GitHub Actions "
    "mints a short-lived OpenID Connect token, exchanges it at Hugging Face for a "
    "one-hour, Space-scoped token via a configured Trusted Publisher, and uploads "
    "the repository with the hf CLI. No Hugging Face token is stored in CI."
)
figure("deploy.png", 3.4,
       "Keyless deployment. GitHub Actions exchanges an OIDC token for a short-lived Hugging Face token via a Trusted Publisher, then uploads the repo to the Space.")
para(
    "The Trusted Publisher on the Space is configured with matching claims "
    "(repository, branch = hugging_face, workflow = deploy-space.yml). Python is "
    "pinned to 3.12 so heavy dependencies resolve to prebuilt wheels; espeak-ng is "
    "installed via packages.txt for Kokoro. Application credentials (an LLM "
    "provider's key) are set as Space secrets — not GitHub secrets — because the "
    "deploy job only uploads files and never runs the app."
)

# ---------------------------------------------------------------- 9 Config
h1("9. Configuration Reference")
para("All runtime configuration is via environment variables / Space secrets.")
table(
    ["Variable", "Purpose", "Default"],
    [
        ["HF_TOKEN", "Auth for the default 'hf' LLM (Inference Providers)", "— (required for hf)"],
        ["HF_MODEL_ID", "Override the HF Inference model", "meta-llama/Llama-3.3-70B-Instruct"],
        ["HF_INFERENCE_PROVIDER", "Pin the routing provider", "auto"],
        ["AWS_ACCESS_KEY_ID / _SECRET_ACCESS_KEY", "Auth for llama / bedrock (Bedrock)", "—"],
        ["AWS_REGION", "Bedrock region", "us-east-1"],
        ["BEDROCK_MODEL_ID / BEDROCK_LLAMA_MODEL_ID", "Override Bedrock model id", "per driver"],
        ["GEMINI_API_KEY", "Auth for the gemini provider", "—"],
        ["NLLB_MODEL_ID", "Override NLLB translation model", "EzekielMW/LuoKslGloss"],
        ["NLLB_TOKENIZER_ID", "Override NLLB tokenizer", "facebook/nllb-200-1.3B"],
        ["ICON_BASE_MODEL", "Override SD base for icon generation", "stable-diffusion-v1-5/stable-diffusion-v1-5"],
        ["ICON_LORA_MODEL_ID", "Override the LoRA adapter source", "bundled src/weights/"],
        ["PORT", "Server port", "7860"],
    ],
)

# ---------------------------------------------------------------- 10 Limitations
h1("10. Known Limitations and Future Work")
bullet("CPU-only Spaces: icon generation and TTS run without a GPU, so generation is minutes per icon; a GPU Space would transform this.")
bullet("Swahili audio: a dedicated Swahili TTS (Sauti / F5-TTS) exists in the codebase but is not yet wired into the app, so Swahili documents currently use the English voice.")
bullet("Per-sentence audio: audio is exported as one combined WAV; a per-sentence set packaged as a ZIP is planned.")
bullet("Symbol coverage: the ARASAAC set has gaps for specialised (medical, legal) vocabulary; the LoRA generator is the fallback for those.")
bullet("Structured output: JSON is recovered by stripping code fences; a provider-native JSON mode would remove this failure class at some cost to portability.")

doc.save(os.path.abspath(OUT))
print("WROTE", os.path.abspath(OUT))
print("size:", os.path.getsize(OUT), "bytes")
