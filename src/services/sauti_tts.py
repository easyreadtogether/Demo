"""
Swahili text-to-speech using the Sauti TTS checkpoint (MsingiAI), a fine-tune
of F5-TTS v1 Base trained on the Google WaxalNLP Swahili subset.

This wraps the upstream F5-TTS inference stack and the Sauti checkpoint into a
single driver. Synthesis is conditioned on text plus a short reference clip
(voice transfer), so a reference audio file and its transcript are required.

Usage:
    from sauti_tts import SautiTTS

    tts = SautiTTS()  # downloads the checkpoint/vocab from the Hub on first use
    tts.synthesize(
        text="Habari, karibu kwenye Sauti TTS.",
        ref_audio="reference.wav",
        ref_text="Habari, karibu kwenye Sauti TTS.",
        output_path="generated.wav",
    )

Requires the upstream F5-TTS package:
    git clone https://github.com/SWivid/F5-TTS.git
    cd F5-TTS && pip install -e .
"""

import torch
from pathlib import Path
from typing import List, Optional, Tuple
from logging import getLogger

logger = getLogger(__name__)


class SautiTTS:
    """Swahili TTS driver around the Sauti F5-TTS checkpoint."""

    HF_REPO = "msingiai/sauti-tts"
    CHECKPOINT_FILE = "model_last.pt"
    VOCAB_FILE = "vocab.txt"
    # Sauti is a fine-tune of the F5-TTS v1 Base architecture.
    MODEL_ARCH = "F5TTS_v1_Base"

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        vocab_path: Optional[str] = None,
        device: Optional[str] = None,
        use_ema: bool = True,
    ):
        """
        Initialize the Sauti TTS driver.

        Args:
            checkpoint_path: Path to ``model_last.pt``. If None, the checkpoint
                             is downloaded from the Hub (``msingiai/sauti-tts``)
                             and cached locally.
            vocab_path: Path to ``vocab.txt``. If None, it is downloaded from
                        the same Hub repo.
            device: Device to run on ('cuda', 'mps', or 'cpu'). Auto-detected
                    if None.
            use_ema: Use the EMA weights bundled in the checkpoint (recommended).
        """
        from f5_tts.api import F5TTS

        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                logger.info("CUDA is available. Using CUDA device.")
                device = "cuda"
            elif torch.backends.mps.is_available():
                logger.info("MPS is available. Using MPS device.")
                device = "mps"
            else:
                logger.info("Using CPU device.")
                device = "cpu"

        self.device = device

        # Resolve checkpoint and vocab, downloading from the Hub if needed.
        if checkpoint_path is None:
            checkpoint_path = self._download(self.CHECKPOINT_FILE)
        if vocab_path is None:
            vocab_path = self._download(self.VOCAB_FILE)

        self.checkpoint_path = str(checkpoint_path)
        self.vocab_path = str(vocab_path)

        logger.info("Loading Sauti checkpoint: %s", self.checkpoint_path)
        logger.info("Vocab: %s", self.vocab_path)
        logger.info("Device: %s", self.device)

        self.model = F5TTS(
            model=self.MODEL_ARCH,
            ckpt_file=self.checkpoint_path,
            vocab_file=self.vocab_path,
            use_ema=use_ema,
            device=self.device,
        )

        logger.info("Sauti TTS loaded successfully.")

    @classmethod
    def _download(cls, filename: str) -> str:
        """Download a single artifact from the Sauti Hub repo, returning its path."""
        from huggingface_hub import hf_hub_download

        logger.info("Downloading %s from %s ...", filename, cls.HF_REPO)
        return hf_hub_download(repo_id=cls.HF_REPO, filename=filename)

    def synthesize(
        self,
        text: str,
        ref_audio: str,
        ref_text: str,
        output_path: Optional[str] = None,
        nfe_step: int = 32,
        cfg_strength: float = 2.0,
        speed: float = 1.0,
        seed: Optional[int] = None,
        remove_silence: bool = True,
    ) -> Tuple["torch.Tensor", int]:
        """
        Synthesize Swahili speech from text, conditioned on a reference voice.

        Args:
            text: Swahili text to speak.
            ref_audio: Path to a short reference WAV clip (the voice to clone).
            ref_text: Transcript of ``ref_audio``. Accuracy strongly affects
                      output quality.
            output_path: Optional path to write the generated WAV.
            nfe_step: Number of function evaluations / sampling steps
                      (higher = better quality, slower).
            cfg_strength: Classifier-free guidance strength (how closely to
                          follow the conditioning).
            speed: Speaking rate multiplier (1.0 = normal).
            seed: Random seed for reproducibility.
            remove_silence: Trim leading/trailing silence from the output.

        Returns:
            Tuple of (waveform, sample_rate).
        """
        if not Path(ref_audio).exists():
            raise FileNotFoundError(f"Reference audio not found: {ref_audio}")

        logger.info("Synthesizing: %s", text[:80])

        wav, sample_rate, _ = self.model.infer(
            ref_file=str(ref_audio),
            ref_text=ref_text,
            gen_text=text,
            file_wave=str(output_path) if output_path else None,
            nfe_step=nfe_step,
            cfg_strength=cfg_strength,
            speed=speed,
            seed=seed,
            remove_silence=remove_silence,
        )

        if output_path:
            logger.info("Wrote audio to: %s", output_path)

        return wav, sample_rate

    def synthesize_batch(
        self,
        texts: List[str],
        ref_audio: str,
        ref_text: str,
        output_dir: Optional[str] = None,
        **kwargs,
    ) -> List[Tuple["torch.Tensor", int]]:
        """
        Synthesize multiple utterances with the same reference voice.

        Args:
            texts: List of Swahili strings to speak.
            ref_audio: Path to the reference WAV clip.
            ref_text: Transcript of the reference clip.
            output_dir: Optional directory to write ``utterance_{i}.wav`` files.
            **kwargs: Additional arguments forwarded to ``synthesize()``.

        Returns:
            List of (waveform, sample_rate) tuples.
        """
        results = []
        out_dir = Path(output_dir) if output_dir else None
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)

        for i, text in enumerate(texts):
            logger.info("Generating %d/%d", i + 1, len(texts))
            output_path = str(out_dir / f"utterance_{i + 1}.wav") if out_dir else None
            results.append(
                self.synthesize(
                    text=text,
                    ref_audio=ref_audio,
                    ref_text=ref_text,
                    output_path=output_path,
                    **kwargs,
                )
            )
        return results


def synthesize_speech(
    text: str,
    ref_audio: str,
    ref_text: str,
    output_path: Optional[str] = None,
    **kwargs,
) -> Tuple["torch.Tensor", int]:
    """
    Convenience function to synthesize a single Swahili utterance.

    Args:
        text: Swahili text to speak.
        ref_audio: Path to the reference WAV clip.
        ref_text: Transcript of the reference clip.
        output_path: Optional path to save the generated WAV.
        **kwargs: Additional arguments passed to ``SautiTTS.synthesize()``.

    Returns:
        Tuple of (waveform, sample_rate).
    """
    tts = SautiTTS()
    return tts.synthesize(
        text=text,
        ref_audio=ref_audio,
        ref_text=ref_text,
        output_path=output_path,
        **kwargs,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sauti TTS — Swahili text-to-speech")
    parser.add_argument("text", type=str, help="Swahili text to synthesize")
    parser.add_argument("--ref-audio", type=str, required=True, help="Reference WAV clip")
    parser.add_argument("--ref-text", type=str, required=True, help="Transcript of the reference clip")
    parser.add_argument("-o", "--output", type=str, default="generated.wav", help="Output WAV path")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model_last.pt")
    parser.add_argument("--vocab", type=str, default=None, help="Path to vocab.txt")
    parser.add_argument("--steps", type=int, default=32, help="Sampling steps (nfe_step)")
    parser.add_argument("--cfg", type=float, default=2.0, help="Guidance strength")
    parser.add_argument("--speed", type=float, default=1.0, help="Speaking rate multiplier")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/mps/cpu)")
    parser.add_argument("--keep-silence", action="store_true", help="Do not trim silence")

    args = parser.parse_args()

    tts = SautiTTS(
        checkpoint_path=args.checkpoint,
        vocab_path=args.vocab,
        device=args.device,
    )

    tts.synthesize(
        text=args.text,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        output_path=args.output,
        nfe_step=args.steps,
        cfg_strength=args.cfg,
        speed=args.speed,
        seed=args.seed,
        remove_silence=not args.keep_silence,
    )

    print(f"Saved: {args.output}")
