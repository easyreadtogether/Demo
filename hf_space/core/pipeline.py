"""
Central orchestrator — instantiates every service once and exposes
high-level methods called directly by Gradio event handlers.
"""

import logging
import uuid
from pathlib import Path

from services.config import Config
from services.llm import LLMDriver
from services.translation import TranslationService
from services.icons import IconGenerator
from services.global_symbols import GlobalSymbolsService
from services.tts import TTSService

logger = logging.getLogger(__name__)


class Pipeline:

    def __init__(self):
        self.config     = Config()
        self.llm        = LLMDriver()
        self.translation = TranslationService()
        self.icons      = IconGenerator()
        self.symbols    = GlobalSymbolsService()
        self.tts        = TTSService()
        self.config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Text simplification ──────────────────────────────────────────────────

    def simplify(self, text: str, context: str = "", terms: str = "", target_language: str = "") -> dict:
        cfg = self.config.simplify_text
        prompt = cfg["system_message"] + "\n\n" + cfg["user_message_template"].format(
            markdown_content=text
        )
        simplified = self.llm.generate_json(prompt)

        val_cfg = self.config.validate_text
        val_prompt = val_cfg["system_message"] + "\n" + val_cfg["user_message_template"].format(
            original_markdown=text,
            simplified_sentences=str(simplified.get("simplified_sentences", [])),
        )
        validation = self.llm.generate_json(val_prompt)

        rev_cfg = self.config.revise_text
        rev_prompt = rev_cfg["system_message"] + "\n" + rev_cfg["user_message_template"].format(
            original_markdown=text,
            simplified_sentences=str(simplified.get("simplified_sentences", [])),
            validation_feedback=str(validation),
        )
        revision = self.llm.generate_json(rev_prompt)

        if target_language and target_language != "None":
            for s in revision.get("revised_sentences", []):
                try:
                    s["translated_sentence"] = self.translation.translate(s["sentence"], target_language)
                except Exception as e:
                    logger.error("Translation error: %s", e)
                    s["translated_sentence"] = ""

        return {
            "title":      simplified.get("title", "Easy Read Document"),
            "sentences":  revision.get("revised_sentences", []),
            "validation": validation,
        }

    def translate(self, text: str, target_language: str) -> str:
        return self.translation.translate(text, target_language)

    # ── Symbol search ────────────────────────────────────────────────────────

    def search_symbols(self, sentences: list[dict]) -> tuple[str, list[dict]]:
        request_id = str(uuid.uuid4())
        out_dir = self.config.OUTPUT_DIR / request_id
        out_dir.mkdir(parents=True, exist_ok=True)

        results = []
        for s in sentences:
            prompt = s.get("image_prompt", s.get("sentence", ""))
            safe   = "_".join(prompt.split())[:60]
            path   = out_dir / f"{safe}.png"

            found = bool(self.symbols.search_and_download(prompt, path))
            results.append({
                **s,
                "symbol_found":      found,
                "symbol_image_path": str(path) if found else None,
            })

        return request_id, results

    # ── AI icon generation ───────────────────────────────────────────────────

    def generate_icons(self, request_id: str, sentences: list[dict]) -> list[dict]:
        out_dir = self.config.OUTPUT_DIR / request_id
        out_dir.mkdir(parents=True, exist_ok=True)

        for s in sentences:
            if s.get("symbol_image_path"):
                s["image_path"] = s["symbol_image_path"]
                continue
            ai_prompt = s.get("ai_prompt") or s.get("image_prompt") or s["sentence"]
            safe = "_".join(ai_prompt.split())[:60]
            path = out_dir / f"ai_{safe}.png"
            try:
                image = self.icons.generate(ai_prompt)
                image.save(path)
                s["image_path"] = str(path)
            except Exception as e:
                logger.error("Icon generation failed for '%s': %s", ai_prompt, e)
                s["image_path"] = None

        return sentences

    # ── Audio synthesis ──────────────────────────────────────────────────────

    def synthesize(self, sentences: list[str]) -> list[bytes]:
        return self.tts.synthesize_batch(sentences)


# Single shared instance loaded once at startup
pipeline = Pipeline()
