"""
Text-to-speech using the Kokoro-82M model (hexgrad/Kokoro-82M).

Kokoro is a lightweight multilingual TTS model. The first character of the
speaker name selects the language pipeline (e.g. 'a' = American English,
'b' = British English, 'f' = French ...), and the rest names the voice pack
(e.g. ``af_heart``, ``bf_lily``).

Models and pipelines are cached so repeated calls reuse the loaded weights.

Usage:
    from kokoro_tts import KokoroTTS

    tts = KokoroTTS()
    buffer = tts.synthesize("Hello, this is a test.", speaker="bf_lily", speed=0.8)
    with open("out.wav", "wb") as f:
        f.write(buffer.read())

Requires:
    pip install kokoro torch scipy numpy
    # plus the espeak-ng system package for phonemization
"""

import io
from typing import Dict, Optional
from logging import getLogger

import numpy as np
import torch
from scipy.io.wavfile import write

logger = getLogger(__name__)


class KokoroTTS:
    """Driver around the Kokoro-82M TTS model with model/pipeline caching."""

    REPO_ID = "hexgrad/Kokoro-82M"
    SAMPLE_RATE = 24000
    DEFAULT_SPEAKER = "af_heart"

    def __init__(self, device: Optional[str] = None):
        """
        Initialize the Kokoro driver.

        Args:
            device: Device to run on ('cuda' or 'cpu'). Auto-detected if None.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self._model = None
        self._pipelines: Dict[str, "object"] = {}

        logger.info("KokoroTTS configured for device: %s", self.device)

    def _get_model(self):
        """Load and cache the Kokoro model."""
        if self._model is None:
            from kokoro import KModel

            logger.info("Loading Kokoro model: %s", self.REPO_ID)
            self._model = KModel(repo_id=self.REPO_ID).to(self.device).eval()
            logger.info("Kokoro model loaded.")
        return self._model

    def _get_pipeline(self, speaker: str):
        """Load and cache the language pipeline for a given speaker."""
        from kokoro import KPipeline

        lang_code = speaker[0]
        if lang_code not in self._pipelines:
            logger.info("Loading Kokoro pipeline for lang_code=%s", lang_code)
            self._pipelines[lang_code] = KPipeline(lang_code=lang_code, model=False)
        return self._pipelines[lang_code]

    def synthesize(
        self,
        text: str,
        speaker: str = DEFAULT_SPEAKER,
        speed: float = 1.0,
    ) -> Optional[io.BytesIO]:
        """
        Synthesize speech and return it as an in-memory WAV buffer.

        Args:
            text: Text to speak.
            speaker: Voice pack name. The first character selects the language.
            speed: Speaking rate multiplier (1.0 = normal).

        Returns:
            A seekable ``io.BytesIO`` WAV buffer, or None if generation failed.
        """
        try:
            pipeline = self._get_pipeline(speaker)
            model = self._get_model()
            pack = pipeline.load_voice(speaker)

            for _, ps, _ in pipeline(text, speaker, speed):
                ref_s = pack[len(ps) - 1]
                audio = model(ps, ref_s, speed).numpy()
                audio_int16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)

                buffer = io.BytesIO()
                write(buffer, self.SAMPLE_RATE, audio_int16)
                buffer.seek(0)
                return buffer
        except Exception:
            logger.exception("Kokoro TTS generation failed")
            return None

    def synthesize_to_file(
        self,
        text: str,
        output_path: str,
        speaker: str = DEFAULT_SPEAKER,
        speed: float = 1.0,
    ) -> bool:
        """
        Synthesize speech and write it to a WAV file.

        Args:
            text: Text to speak.
            output_path: Destination WAV path.
            speaker: Voice pack name.
            speed: Speaking rate multiplier.

        Returns:
            True on success, False if generation failed.
        """
        buffer = self.synthesize(text, speaker=speaker, speed=speed)
        if buffer is None:
            return False

        with open(output_path, "wb") as f:
            f.write(buffer.read())
        logger.info("Wrote audio to: %s", output_path)
        return True


def generate_tts(
    text: str,
    speed: float = 1.0,
    speaker_name: str = KokoroTTS.DEFAULT_SPEAKER,
) -> Optional[io.BytesIO]:
    """
    Convenience function mirroring the original Kokoro snippet's signature.

    Args:
        text: Text to speak.
        speed: Speaking rate multiplier.
        speaker_name: Voice pack name.

    Returns:
        A WAV buffer, or None on failure.
    """
    tts = generate_tts._driver  # reuse a cached driver across calls
    return tts.synthesize(text, speaker=speaker_name, speed=speed)


# Cache a single driver so repeated convenience-function calls reuse weights.
generate_tts._driver = KokoroTTS()


if __name__ == "__main__":
    text = (
        "\n\nThe ministers agree to:\n"
        "1. Create more jobs for refugees, returnees, and host communities.\n"
        "2. Use a plan to help these people.\n"
        "3. Make sure governments include the needs of these people in their plans.\n"
        "4. Help these people get good education and find jobs.\n"
    ).strip().replace("\n", ". ").strip()

    speaker = "bf_lily"
    speed = 0.8

    tts = KokoroTTS()
    if tts.synthesize_to_file(text, "tts_output.wav", speaker=speaker, speed=speed):
        print("Saved audio to: tts_output.wav")
    else:
        print("TTS generation failed.")
