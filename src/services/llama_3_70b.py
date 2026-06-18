"""
LLaMA 3 70B text generation via AWS Bedrock (meta.llama3-70b-instruct).

This driver exposes the same ``generate_text(prompt) -> str`` interface as
``GeminiDriver`` so the two are interchangeable inside the Controller.

Requires AWS credentials with Bedrock access (env, shared config, or instance
role) and the ``boto3`` package. The model id and region can be overridden via
the ``BEDROCK_LLAMA_MODEL_ID`` and ``AWS_REGION`` environment variables.

Usage:
    from services.llama_3_70b import LlamaDriver

    llm = LlamaDriver()
    text = llm.generate_text("Summarise the following ...")
"""

import json
import os
from logging import getLogger

logger = getLogger(__name__)


class LlamaDriver:
    """Text generation backed by Meta Llama 3 70B Instruct on AWS Bedrock."""

    DEFAULT_MODEL_ID = "meta.llama3-70b-instruct-v1:0"
    DEFAULT_REGION = "us-east-1"

    def __init__(
        self,
        model_id: str = None,
        region: str = None,
        max_gen_len: int = 2048,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ):
        """
        Initialize the Bedrock-backed Llama driver.

        Args:
            model_id: Bedrock model id. Defaults to ``BEDROCK_LLAMA_MODEL_ID``
                      env var or ``meta.llama3-70b-instruct-v1:0``.
            region: AWS region. Defaults to ``AWS_REGION`` env var or us-east-1.
            max_gen_len: Maximum tokens to generate.
            temperature: Sampling temperature (lower = more deterministic).
            top_p: Nucleus sampling probability.
        """
        import boto3

        self.model_id = model_id or os.getenv("BEDROCK_LLAMA_MODEL_ID", self.DEFAULT_MODEL_ID)
        region = region or os.getenv("AWS_REGION", self.DEFAULT_REGION)
        self.max_gen_len = max_gen_len
        self.temperature = temperature
        self.top_p = top_p

        self.client = boto3.client("bedrock-runtime", region_name=region)
        logger.info("LlamaDriver using Bedrock model %s in %s", self.model_id, region)

    def generate_text(self, prompt: str) -> str:
        """
        Generate a completion for the given prompt.

        Args:
            prompt: The full prompt text.

        Returns:
            The generated text, stripped of surrounding whitespace.
        """
        # Wrap the prompt in the Llama 3 instruct chat template.
        formatted_prompt = (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{prompt}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )

        body = json.dumps({
            "prompt": formatted_prompt,
            "max_gen_len": self.max_gen_len,
            "temperature": self.temperature,
            "top_p": self.top_p,
        })

        response = self.client.invoke_model(modelId=self.model_id, body=body)
        payload = json.loads(response["body"].read())
        return payload.get("generation", "").strip()
