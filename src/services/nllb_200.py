"""
Translation via NLLB-200, using the LuoKslGloss fine-tune.

Exposes the same ``translate(text, target_language)`` interface as
``GoogleTranslateDriver`` so the two are interchangeable inside the Controller.

The model (``EzekielMW/LuoKslGloss``) is a seq2seq fine-tune that shares the
``facebook/nllb-200-1.3B`` tokenizer. Language codes are the short forms below;
ISO 639-1 aliases ("sw", "en") are accepted so callers can pass the same codes
Google Translate takes.

The model is ~1.3B parameters and is loaded lazily on the first translate()
call — constructing the driver is cheap.

Requires:
    pip install torch transformers sentencepiece

Usage:
    from src.services.nllb_200 import NLLBDriver

    translator = NLLBDriver()
    translator.translate("The ministers agree to create more jobs.", "swa")
"""

import os
from logging import getLogger
from typing import List, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, NllbTokenizer

logger = getLogger(__name__)

DEFAULT_TOKENIZER_ID = "facebook/nllb-200-1.3B"
DEFAULT_MODEL_ID = "EzekielMW/LuoKslGloss"

# Short code -> FLORES-200 code understood by the NLLB tokenizer.
CODE_MAPPING = {
    "eng": "eng_Latn",
    "swa": "swh_Latn",
    "ksl": "ace_Latn",  # Kenyan Sign Language gloss, trained into this slot
    "luo": "luo_Latn",
}

# ISO 639-1 aliases, so "sw" works as well as "swa".
ALIASES = {
    "en": "eng",
    "sw": "swa",
    "sh": "swa",
}


class NLLBDriver:
    """Translate text with the NLLB-200 LuoKslGloss model."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        tokenizer_id: Optional[str] = None,
        device: Optional[str] = None,
        source_language: str = "eng",
        max_length: int = 100,
        num_beams: int = 5,
    ):
        """
        Args:
            model_id: Seq2seq model to load. Defaults to ``NLLB_MODEL_ID`` env
                var or ``EzekielMW/LuoKslGloss``.
            tokenizer_id: Tokenizer to load. Defaults to ``NLLB_TOKENIZER_ID``
                env var or ``facebook/nllb-200-1.3B``.
            device: 'cuda', 'mps' or 'cpu'. Auto-detected if None.
            source_language: Language the input text is in.
            max_length: Maximum generated length.
            num_beams: Beam count for generation.
        """
        self.model_id = model_id or os.getenv("NLLB_MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer_id = tokenizer_id or os.getenv(
            "NLLB_TOKENIZER_ID", DEFAULT_TOKENIZER_ID
        )
        self.source_language = self._resolve_code(source_language)
        self.max_length = max_length
        self.num_beams = num_beams

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        self._model = None
        self._tokenizer = None

        logger.info("NLLBDriver configured for device: %s", self.device)

    @staticmethod
    def _resolve_code(language: str) -> str:
        """Normalise a caller-supplied language code to a supported short code."""
        code = (language or "").strip().lower()
        code = ALIASES.get(code, code)

        if code in CODE_MAPPING:
            return code

        supported = ", ".join(sorted(CODE_MAPPING))
        raise ValueError(
            f"NLLB driver does not support language '{language}'. "
            f"Supported: {supported} (or the aliases {', '.join(sorted(ALIASES))})."
        )

    def _load(self):
        """Load and cache the tokenizer and model."""
        if self._model is not None:
            return

        logger.info("Loading NLLB tokenizer: %s", self.tokenizer_id)
        tokenizer = NllbTokenizer.from_pretrained(
            self.tokenizer_id, src_lang="eng_Latn", tgt_lang="eng_Latn"
        )

        # The model was trained against the short codes, so register each one as
        # an alias for the id of its FLORES-200 equivalent. Without this,
        # convert_tokens_to_ids("swa") returns the unk id and generation is
        # forced to the wrong language.
        for short_code, flores_code in CODE_MAPPING.items():
            tokenizer._added_tokens_encoder[short_code] = tokenizer.convert_tokens_to_ids(
                flores_code
            )

        logger.info("Loading NLLB model: %s", self.model_id)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id).to(self.device)
        model.eval()

        self._tokenizer = tokenizer
        self._model = model
        logger.info("NLLB model loaded on %s", self.device)

    def translate(self, text: str, target_language: str) -> str:
        """
        Translate a single string.

        Args:
            text: Text to translate.
            target_language: Target code, e.g. "swa"/"sw", "luo", "ksl".

        Returns:
            The translated text. Returns the original text on failure.
        """
        if not text or not text.strip():
            return text

        try:
            target = self._resolve_code(target_language)
            self._load()

            inputs = self._tokenizer(text.lower(), return_tensors="pt").to(self.device)
            # Override the leading language token with the source language.
            inputs["input_ids"][0][0] = self._tokenizer.convert_tokens_to_ids(
                self.source_language
            )

            with torch.inference_mode():
                tokens = self._model.generate(
                    **inputs,
                    forced_bos_token_id=self._tokenizer.convert_tokens_to_ids(target),
                    max_length=self.max_length,
                    num_beams=self.num_beams,
                )

            return self._tokenizer.batch_decode(tokens, skip_special_tokens=True)[0]
        except Exception:
            logger.exception("NLLB translation failed; returning original text")
            return text

    def translate_batch(self, texts: List[str], target_language: str) -> List[str]:
        """
        Translate a list of strings into the same target language.

        Args:
            texts: Strings to translate.
            target_language: Target code.

        Returns:
            List of translated strings (positionally aligned with ``texts``).
        """
        return [self.translate(text, target_language) for text in texts]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Translate text with NLLB-200")
    parser.add_argument("text", type=str, help="Text to translate")
    parser.add_argument("--target", type=str, default="swa", help="Target language code")
    parser.add_argument("--source", type=str, default="eng", help="Source language code")
    args = parser.parse_args()

    driver = NLLBDriver(source_language=args.source)
    print(driver.translate(args.text, args.target))
