---
title: EasyRead Demo
emoji: 📖
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
python_version: "3.12"
pinned: false
short_description: Turn documents into Easy Read sentences, symbols and audio
---

# EasyRead

Turn dense documents into **Easy Read**: short sentences, one idea each, paired
with an AAC symbol and optional audio — for people who find standard written
information hard to read.

The pipeline is **simplify → validate → revise → illustrate**, driven by an LLM
and the [Global Symbols](https://globalsymbols.com) AAC libraries.

## Running the Space

The Space is deployed from GitHub Actions on every push to `hugging_face`
(see [.github/workflows/deploy-space.yml](.github/workflows/deploy-space.yml)),
authenticating via a Hugging Face **Trusted Publisher** — there is no `HF_TOKEN`
secret in the repo.

### Space secrets

The Space needs credentials for whichever LLM provider you select in the UI.
Set these under **Settings → Variables and secrets** on the Space itself (they
are *not* GitHub secrets — the deploy job only uploads files, it never runs the app):

| Secret | Needed for |
| --- | --- |
| `HF_TOKEN` | **`hf` provider (default)** — Llama via HF Inference Providers. Fine-grained token with "Make calls to Inference Providers"; your account must have accepted the Llama 3.3 license |
| `HF_MODEL_ID` | optional, defaults to `meta-llama/Llama-3.3-70B-Instruct` |
| `HF_INFERENCE_PROVIDER` | optional, defaults to `auto` (e.g. `together`, `fireworks`) |
| `AWS_ACCESS_KEY_ID` | `llama` and `bedrock` providers (AWS Bedrock) |
| `AWS_SECRET_ACCESS_KEY` | `llama` and `bedrock` providers |
| `AWS_REGION` | optional, defaults to `us-east-1` |
| `BEDROCK_LLAMA_MODEL_ID` | optional, defaults to `meta.llama3-70b-instruct-v1:0` |
| `GEMINI_API_KEY` | `gemini` provider |

Symbol lookup (Global Symbols) and Google translation (`deep-translator`) need
no credentials.

Icon generation (opt-in) uses the bundled EasyRead LoRA in `src/weights/` on the
SD 1.5 base `stable-diffusion-v1-5/stable-diffusion-v1-5`. Override either with
`ICON_LORA_MODEL_ID` / `ICON_BASE_MODEL`.

## Local development

```bash
pip install -r requirements.txt
python app.py                       # Gradio UI on http://localhost:7860
python controller.py "Some text" --llm gemini --translation google
```

## Layout

```
app.py               Gradio UI
controller.py        Pipeline orchestration
src/prompts/         Prompt templates (simplify, validate, revise, translate)
src/services/        LLM, translation, TTS, symbol and icon backends
src/utils/           Config loading and DOCX export
src/weights/         LoRA adapter for the icon generator (Git LFS)
```
