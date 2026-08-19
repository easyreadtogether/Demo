"""
Text-to-speech using Kokoro-82M (hexgrad/Kokoro-82M) loaded from HF Hub.
Returns raw WAV bytes per sentence — no FastAPI, no subprocess.
"""

import io
import logging
import numpy as np
import soundfile as sf
import torch

logger = logging.getLogger(__name__)


class TTSService:
    LANG_CODE = "a"   # American English
    DEFAULT_VOICE = "af_heart"
    DEFAULT_SPEED = 0.8

    def __init__(self):
        from kokoro import KPipeline
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading Kokoro TTS pipeline on %s", device)
        self.pipeline = KPipeline(lang_code=self.LANG_CODE, device=device)
        logger.info("TTS pipeline ready.")

    def synthesize_one(self, text: str, voice: str = DEFAULT_VOICE, speed: float = DEFAULT_SPEED) -> bytes:
        chunks = [audio for _, _, audio in self.pipeline(text, voice=voice, speed=speed)]
        audio = np.concatenate(chunks) if chunks else np.zeros(24000, dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, audio, samplerate=24000, format="WAV")
        buf.seek(0)
        return buf.read()

    def synthesize_batch(
        self,
        sentences: list[str],
        voice: str = DEFAULT_VOICE,
        speed: float = DEFAULT_SPEED,
    ) -> list[bytes]:
        return [self.synthesize_one(s, voice, speed) for s in sentences]
