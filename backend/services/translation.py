import torch
from transformers import AutoModelForSeq2SeqLM, NllbTokenizer
from logging import getLogger

logger = getLogger(__name__)

# Maps user-facing language names and internal short codes to NLLB BCP-47 tags
LANGUAGE_TO_NLLB: dict[str, str] = {
    "Swahili": "swh_Latn",
    "French":  "fra_Latn",
    "Spanish": "spa_Latn",
    "German":  "deu_Latn",
    "Luo":     "luo_Latn",
    # short codes (used internally and in the original translate() script)
    "swa": "swh_Latn",
    "ksl": "ace_Latn",
    "luo": "luo_Latn",
    "eng": "eng_Latn",
}

_SOURCE_LANG = "eng_Latn"


class TranslationService:
    TOKENIZER_ID = "facebook/nllb-200-1.3B"
    MODEL_ID = "EzekielMW/LuoKslGloss"

    def __init__(self):
        self.device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        logger.info("Loading NLLB tokenizer from %s", self.TOKENIZER_ID)
        self.tokenizer = NllbTokenizer.from_pretrained(
            self.TOKENIZER_ID,
            src_lang=_SOURCE_LANG,
            tgt_lang=_SOURCE_LANG,
        )
        logger.info("Loading NLLB model from %s on %s", self.MODEL_ID, self.device)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.MODEL_ID).to(self.device)
        logger.info("NLLB translation model ready.")

    def translate(self, text: str, target_language: str, source_language: str = "eng") -> str:
        """Translate *text* from *source_language* to *target_language*.

        Args:
            text: Source text (English by default).
            target_language: Display name ("Swahili") or NLLB short code ("swa").
            source_language: NLLB short code for the source (default "eng").

        Returns:
            Translated string.

        Raises:
            ValueError: If the target language is not in LANGUAGE_TO_NLLB.
        """
        tgt_nllb = LANGUAGE_TO_NLLB.get(target_language)
        if not tgt_nllb:
            raise ValueError(
                f"Unsupported target language '{target_language}'. "
                f"Supported values: {sorted(LANGUAGE_TO_NLLB)}"
            )

        src_nllb = LANGUAGE_TO_NLLB.get(source_language, _SOURCE_LANG)

        inputs = self.tokenizer(text.lower(), return_tensors="pt").to(self.device)
        # Override the leading token to the source-language sentinel
        inputs["input_ids"][0][0] = self.tokenizer.convert_tokens_to_ids(src_nllb)

        translated_tokens = self.model.generate(
            **inputs,
            forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(tgt_nllb),
            max_length=100,
            num_beams=5,
        )
        return self.tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
