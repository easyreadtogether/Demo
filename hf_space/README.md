---
title: EasyRead Document Simplification
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "4.0"
app_file: app.py
pinned: false
license: mit
---

# EasyRead — Document Simplification

Converts complex documents into Easy Read format with pictogram icons, optional translation, and text-to-speech audio.

## Required Secrets (HF Space Settings → Secrets)

| Secret | Description |
|--------|-------------|
| `GEMINI_API_KEY` | Google Gemini API key (primary LLM) |
| `AWS_BEDROCK_ACCESS_KEY_ID` | Optional — Bedrock/Llama 3 fallback |
| `AWS_BEDROCK_SECRET_ACCESS_KEY` | Optional |
| `AWS_BEDROCK_REGION` | Optional (default: `us-east-1`) |
| `AWS_BEDROCK_MODEL_ID` | Optional (default: `amazon.nova-lite-v1:0`) |
| `ICON_LORA_REPO` | HF Hub repo ID containing the ETH EasyRead LoRA weights, e.g. `your-org/eth-easyread-lora` |
| `ICON_LORA_TRIGGER` | Instance token prepended to prompts (default: `sks`) |

## Uploading the ETH LoRA Weights

The ETH Zurich EasyRead LoRA weights are stored locally in `backend/weights/` of this repo.
To make them available on HF Hub:

```bash
huggingface-cli login
huggingface-cli upload your-org/eth-easyread-lora ./backend/weights/
```

Then set `ICON_LORA_REPO=your-org/eth-easyread-lora` in Space Secrets.
