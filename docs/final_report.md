# Executive Summary

EasyReadTogether is an AI-powered platform that turns complex documents — such as policy briefs, health leaflets, and government forms — into simple, easy-to-follow content. It supports both English and Swahili and produces outputs in three formats: plain simplified text, pictogram illustrations, and spoken audio.

The platform was built to serve people with cognitive disabilities, low literacy, or limited language proficiency — groups who are often excluded when information is only available in dense, formal writing. By combining AI text simplification, translation, and text-to-speech in a single tool, EasyReadTogether closes that gap.

This report covers what was built, how the platform works at a high level, how it was tested, and the key challenges encountered along the way.

# Objective

Make written information accessible to everyone — regardless of reading level, cognitive ability, or preferred language. The platform takes any document and produces a version that is shorter, clearer, illustrated with relevant pictures, and available as audio when needed.

# Scope

**Platform consolidation:** Two separate early prototypes — one focused on translation and audio, the other on text simplification and images — were merged into a single, coherent product that users can access through one web interface.

**Web application:** A live, publicly accessible demo was deployed at [demo.easyreadtogether.ai](http://demo.easyreadtogether.ai), allowing stakeholders and end users to test the full workflow in real time.

**Multilingual support:** The platform simplifies text in English first, then translates the result into Swahili (with French, Spanish, and German also available), so the same document can reach a much wider audience.

**Pictogram generation:** Two sources of images are used — a library of over 25,000 internationally recognised symbols, and a custom AI image generator trained specifically to produce the clean, simple icons required by Easy Read standards.

**Text-to-speech audio:** Every simplified sentence can be read aloud in English (and Swahili through a dedicated model), making the content accessible to people who prefer listening.

**Quality assurance:** Outputs were tested against established readability standards and reviewed by human evaluators to ensure the simplified content stays accurate and meaningful.

# Key Deliverables

## Technical Architecture

### System Design

The platform runs on a single cloud server hosted on Amazon Web Services. It is made up of four independent services — the user interface, the processing engine, the audio generator, and file storage — all running alongside each other in isolated containers. This design means each part can be updated or scaled independently without affecting the others.

The diagram below shows how these components connect and communicate.

```mermaid
graph TB
subgraph Client["Client Browser"]
    User((User))
end

subgraph EC2["Amazon EC2 — T4 GPU Instance"]
    subgraph DockerNet["Docker Network: easyread"]
        Nginx["nginx.easyread\n:80 / :443\n(Nginx Reverse Proxy)"]

        subgraph FE["frontend.easyread :7860"]
            GradioUI["Gradio UI\n(main.py)"]
            BackendClient["BackendClient\n(utils/backend.py)"]
            Exporters["Exporters\n(docx / markdown / audio)"]
        end

        subgraph BE["backend.easyread :8000"]
            FastAPI["FastAPI\n(api.py)"]
            Controller["Controller\n(controller.py)"]
            GeminiSvc["GeminiDriver\n(services/gemini.py)"]
            BedrockSvc["BedrockDriver\n(services/bedrock.py)"]
            IconGen["IconGenerator\n(services/icons.py)\nSD v1.5 + ETH LoRA"]
            GlobalSym["GlobalSymbolsService\n(services/global_symbols.py)"]
            Storage["StorageDriver\n(services/storage.py)"]
            Config["Config\n(services/config.py)"]
        end

        subgraph TTS["tts.easyread :8001"]
            TTSApi["FastAPI TTS\n(api.py)"]
            Kokoro["Kokoro-82M\nTTS Pipeline"]
        end

        MinIO["minio\n:9000 S3 API\n:9001 Console"]
    end
end

subgraph External["External APIs"]
    GeminiAPI["Google Gemini API\n(text generation)"]
    BedrockAPI["AWS Bedrock API\n(Llama 3 fallback)"]
    GlobalSymAPI["Global Symbols API\n(ARASAAC symbol search)"]
end

User -- "HTTPS" --> Nginx
Nginx -- "proxy :7860" --> GradioUI
GradioUI --> BackendClient
BackendClient -- "HTTP REST" --> FastAPI
FastAPI --> Controller
Controller --> GeminiSvc
Controller --> BedrockSvc
Controller --> IconGen
Controller --> GlobalSym
Controller --> Storage
GeminiSvc -- "API call" --> GeminiAPI
BedrockSvc -- "API call" --> BedrockAPI
GlobalSym -- "REST" --> GlobalSymAPI
FastAPI -- "proxy /synthesize" --> TTSApi
TTSApi --> Kokoro
Storage -- "S3 protocol" --> MinIO
```

### User Interaction Sequence

The diagram below shows what happens step by step from the moment a user submits text to the moment they download their finished Easy Read document.

```mermaid
sequenceDiagram
actor User
participant UI as Frontend (Gradio)
participant BE as Backend (FastAPI)
participant LLM as LLM (Gemini/Bedrock)
participant GS as Global Symbols
participant LoRA as ETH LoRA Model
participant TTS as TTS (Kokoro)

User->>UI: Paste text + settings
UI->>BE: POST /sentence/simplify
BE->>LLM: simplify → validate → revise
LLM-->>BE: revised sentences + image prompts
BE-->>UI: SimplifiedTextResponse
UI->>User: Review & edit sentences table

User->>UI: Approve sentences
UI->>BE: POST /sentence/search-symbols
BE->>GS: search pictogram per sentence
GS-->>BE: symbol PNG (or not found)
BE-->>UI: found / not-found per sentence
UI->>User: Symbol results + AI prompt editor

User->>UI: Confirm prompts
UI->>BE: POST /sentence/generate-ai-icons
BE->>GS: reuse matched symbols
BE->>LoRA: generate icon for unmatched sentences
LoRA-->>BE: pictogram PNG
BE-->>UI: icon paths
UI->>User: Easy Read document (text + icons)

User->>UI: Generate Audio
UI->>BE: POST /sentence/synthesize
BE->>TTS: synthesize each sentence
TTS-->>BE: WAV files
BE-->>UI: audio files
UI->>User: Inline audio players + export (DOCX / ZIP)
```

### Frontend

The web interface guides users through four clear steps, each appearing only when the previous one is complete. No technical knowledge is required — the user pastes text, reviews suggestions, and clicks through to a finished document.

| Step | What the user does | What they get |
|------|--------------------|---------------|
| 1 | Paste the source text, add optional context, choose a language | The AI returns a simplified version broken into short, clear sentences |
| 2 | Review and edit the suggested sentences | A table where each sentence and its suggested image keyword can be adjusted before moving on |
| 3 | Confirm or customise the image prompts | A preview of matched pictogram symbols; sentences without a match are queued for AI image generation |
| 4 | View the finished document | Sentence and icon pairs, with optional translation, inline audio playback, and download buttons for Word, Markdown, or audio ZIP |

The interface is designed to run on HuggingFace Spaces — a popular free platform for AI demos — in addition to the live EC2 deployment, meaning it can be shared with stakeholders and community partners at no extra hosting cost.

### Backend

The processing engine sits behind the interface and handles all the AI work invisibly. When the user clicks a button, the engine:

1. **Simplifies the text** using a large language model (Google Gemini, with Amazon's Llama 3 as a backup). The AI runs the text through three passes — simplify, check for accuracy, then refine — before returning the result.
2. **Finds pictograms** by searching a database of over 25,000 internationally recognised symbols. Each simplified sentence is matched to the most relevant symbol automatically.
3. **Generates missing images** using the custom ETH Zurich AI model for any sentence that did not match an existing symbol.
4. **Produces audio** by passing the final sentences to a dedicated text-to-speech engine running on the same server.

The engine is built to be resilient: if one AI provider is unavailable, it automatically switches to a backup. All generated files — images and audio — are stored securely and served back to the browser on demand.

## Functional Web Platform

The live demo is accessible at [demo.easyreadtogether.ai](http://demo.easyreadtogether.ai). It supports end-to-end document simplification in a single browser session, with no account or installation required. Users can export their finished Easy Read document as a Word file, a Markdown file, or download all audio clips as a single ZIP archive.

## Text Simplification Engine

The simplification engine is the core of the platform. It uses a large language model — an AI trained on vast amounts of text — to rewrite complex source material as a series of short, clear sentences that follow Easy Read guidelines. Each sentence is also tagged with a suggested image keyword, which feeds directly into the pictogram search step.

To keep outputs accurate, the engine runs a self-checking loop: after the initial simplification, a second AI pass reviews the result against the original to flag anything that was lost or distorted. A third pass then incorporates that feedback before the result is shown to the user. This three-stage process significantly reduces the risk of the AI omitting important information or changing the meaning of the original text.

## Swahili Translation Module

Rather than trying to simplify text directly in Swahili — which would require large amounts of Swahili training data that are currently scarce — the platform uses a two-step approach: simplify in English first, then translate the simplified result into Swahili. This produces cleaner, more reliable Swahili output than direct simplification would allow.

The translation engine is a specialised multilingual AI model (Meta's NLLB-200, trained across 200 languages) with an additional post-processing step to improve Swahili-specific phrasing and grammar. French, Spanish, and German are also supported through the same translation layer, using Google Gemini for those languages.

## AI Models

### ETH Zurich Icon Generation Model

Standard AI image generators produce detailed, photorealistic, or stylistically complex images that are hard for people with cognitive disabilities to interpret. The ETH Zurich model was purpose-built to solve this problem: it generates simple, clean, centred pictograms in the Easy Read visual style.

The model was trained on thousands of existing Easy Read symbols drawn from three well-established accessibility libraries — ARASAAC, OpenMoji, and the Learning Disability Service collection. Captions for each image were generated automatically to improve how well the model understands what a symbol represents.

The quality of each generated image is scored automatically against six accessibility criteria:

| Criterion | What it checks |
|-----------|---------------|
| Colour simplicity | Images use a limited, clear colour palette |
| Clean lines | Outlines are crisp with minimal background clutter |
| Clear subject | One dominant object is visible at a glance |
| Contrast | The subject stands out clearly from the background |
| Stroke width | Outlines are thick enough to read at small sizes |
| Centering | The main subject is centred in the frame |

The model also supports optional customisation of background colour, skin tone, and hair colour, enabling more inclusive and representative outputs.

**Research reference:** [ACM Digital Library — EasyRead Pictogram Generation](https://dl.acm.org/doi/10.1145/3772363.3798916)

### Text Simplification Model

The platform uses Google Gemini as its primary language model for text simplification, validation, revision, and translation. Amazon Bedrock (running Meta's Llama 3) is configured as a fallback, so the platform continues to operate if the primary provider is unavailable. The prompts guiding the AI were carefully engineered and tested across multiple document types to produce consistent, accurate Easy Read output.

### Swahili Translation Model

The Swahili translation layer is powered by Meta's NLLB-200 model — a dedicated multilingual translation system trained across 200 languages, including low-resource African languages. An additional correction layer addresses common Swahili grammatical patterns that general-purpose models tend to handle poorly.

### Text to Speech

#### English

The English audio output uses Kokoro-82M, a compact and fast text-to-speech model. Speech rate is set slightly below the default (0.8×) to improve clarity for listeners who benefit from a slower, more deliberate pace.

#### Swahili

Swahili audio is produced by the Sauti TTS model, a dedicated Swahili-language text-to-speech system, ensuring natural-sounding output in the local language rather than a generic multilingual approximation.

## Deployment Environment

### Continuous Integration & Deployment (CI/CD)

The platform uses an automated deployment pipeline so that code changes tested by the development team are pushed to the live server without manual steps, reducing the risk of human error during updates.

### HuggingFace

The frontend is also packaged for HuggingFace Spaces, a widely used free-hosting platform for AI applications. This allows the platform to be shared quickly with partners, evaluators, or the open-source community without requiring a separate hosting arrangement.

### Amazon EC2 Instance

The production environment runs on a GPU-equipped cloud server (Amazon EC2, 4 processors, 16 GB memory, Nvidia T4 graphics card). The GPU is what makes real-time image generation possible without long wait times. The server is secured with HTTPS and accessible via the custom domain [demo.easyreadtogether.ai](http://demo.easyreadtogether.ai).

## Documentation

The project includes the following documentation for developers and future contributors:

* Introduction — what the platform does and who it is for
* Architecture — how the services fit together
* Environment Variables — configuration reference for deployment
* Deployment Guide — step-by-step instructions for standing up the platform
* Development Guide — how to run the project locally and contribute changes

# Testing & Validation

## Functional Testing

All user-facing features were tested end-to-end using real documents submitted through the web interface. The platform logs every interaction, and the team collected approximately **52 real sessions** stored on the server, providing a concrete record of how the tool performs in practice across a range of text types and lengths.

## Model Validation

To assess the quality of the AI simplification, three different prompt approaches were tested against two benchmark documents — one in a health context and one in a policy context. Each version was scored using five established readability measures:

| Metric | What it measures |
|--------|-----------------|
| Flesch Reading Ease | Overall ease of reading (higher = easier) |
| SMOG Index | Estimated years of education needed to understand the text |
| Dale-Chall Score | How many unfamiliar words appear |
| Flesch-Kincaid Grade Level | US school grade equivalent |
| McAlpine EFLAW Score | Suitability for non-native English readers |

Results were compared across four versions of each document: the original text, a human-written Easy Read version, and the outputs from each of the three AI prompt approaches. This comparison allowed the team to identify which prompt strategy most closely matched the quality of a professionally produced Easy Read document.

# Challenges & Mitigation

# Conclusions
