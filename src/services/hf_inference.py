"""
Text generation via Hugging Face Inference Providers (serverless).

Exposes the same ``generate_text(prompt) -> str`` interface as the other LLM
drivers so it is interchangeable inside the Controller. This is the natural
default when the app runs on Hugging Face Spaces: it calls a Llama model through
HF's serverless Inference Providers rather than a cloud vendor's own API, so the
only credential needed is a Hugging Face token.

Auth:
    Set ``HF_TOKEN`` (a fine-grained token with the "Make calls to Inference
    Providers" permission). On a Space, add it under Settings -> Variables and
    secrets. Requests draw on your account's monthly inference credits.

Model:
    Defaults to ``meta-llama/Llama-3.3-70B-Instruct`` (a gated repo — your HF
    account must have accepted its license). Override with ``HF_MODEL_ID``.
    The routing provider defaults to ``auto`` (HF picks an available one) and
    can be pinned with ``HF_INFERENCE_PROVIDER`` (e.g. ``together``, ``fireworks``).

Requires:
    huggingface_hub >= 1.19.0 (already a project dependency).

Usage:
    from src.services.hf_inference import HFInferenceDriver

    llm = HFInferenceDriver()
    text = llm.generate_text("Summarise the following ...")
"""

import os
from logging import getLogger
from typing import Optional

logger = getLogger(__name__)

DEFAULT_MODEL_ID = "meta-llama/Llama-3.3-70B-Instruct"
DEFAULT_PROVIDER = "auto"


class HFInferenceDriver:
    """Text generation backed by Hugging Face Inference Providers."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        provider: Optional[str] = None,
        token: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ):
        """
        Args:
            model_id: HF model repo id. Defaults to ``HF_MODEL_ID`` env var or
                ``meta-llama/Llama-3.3-70B-Instruct``.
            provider: Inference Provider to route to. Defaults to
                ``HF_INFERENCE_PROVIDER`` env var or ``auto``.
            token: HF token. Defaults to ``HF_TOKEN`` env var (or the ambient
                login if one is configured).
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (low = more deterministic, matching
                the other drivers' structured-output settings).
            top_p: Nucleus sampling probability.
        """
        from huggingface_hub import InferenceClient

        self.model_id = model_id or os.getenv("HF_MODEL_ID", DEFAULT_MODEL_ID)
        self.provider = provider or os.getenv("HF_INFERENCE_PROVIDER", DEFAULT_PROVIDER)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p

        self.client = InferenceClient(
            model=self.model_id,
            provider=self.provider,
            token=token or os.getenv("HF_TOKEN"),
        )
        logger.info(
            "HFInferenceDriver using %s via provider '%s'", self.model_id, self.provider
        )

    def generate_text(self, prompt: str) -> str:
        """
        Generate a completion for the given prompt.

        Args:
            prompt: The full prompt text.

        Returns:
            The generated text, stripped of surrounding whitespace.
        """
        completion = self.client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        return (completion.choices[0].message.content or "").strip()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate text via HF Inference Providers")
    parser.add_argument("prompt", type=str, help="Prompt to send")
    parser.add_argument("--model", type=str, default=None, help="HF model id")
    parser.add_argument("--provider", type=str, default=None, help="Inference provider")
    args = parser.parse_args()

    driver = HFInferenceDriver(model_id=args.model, provider=args.provider)
    print(driver.generate_text(args.prompt))
