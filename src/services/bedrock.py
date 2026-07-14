"""
Text generation via the AWS Bedrock Converse API.

Exposes the same ``generate_text(prompt) -> str`` interface as ``GeminiDriver``
and ``LlamaDriver`` so the three are interchangeable inside the Controller.

Where ``LlamaDriver`` (src/services/llama_3_70b.py) calls ``invoke_model`` with a
hand-built Llama 3 chat template, this driver uses Bedrock's higher-level
``converse`` API, which handles prompt formatting itself and works across the
Llama 3.x family.

Requires AWS credentials with Bedrock access (env, shared config, or instance
role). Model id and region can be overridden via ``BEDROCK_MODEL_ID`` and
``AWS_REGION``.

Usage:
    from src.services.bedrock import BedrockDriver

    llm = BedrockDriver()
    text = llm.generate_text("Summarise the following ...")
"""

import os
from logging import getLogger
from typing import Optional

logger = getLogger(__name__)

# Bedrock exposes these behind a geographic inference profile, hence the "us."
# prefix applied at call time.
SUPPORTED_MODELS = [
    "meta.llama3-2-1b-instruct-v1:0",
    "meta.llama3-2-3b-instruct-v1:0",
    "meta.llama3-1-8b-instruct-v1:0",
    "meta.llama3-3-70b-instruct-v1:0",
]


class BedrockDriver:
    """Text generation backed by the AWS Bedrock Converse API."""

    DEFAULT_MODEL_ID = "meta.llama3-3-70b-instruct-v1:0"
    DEFAULT_REGION = "us-east-1"

    def __init__(
        self,
        model_id: Optional[str] = None,
        region: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.5,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None,
    ):
        """
        Args:
            model_id: Bedrock model id, without the inference-profile prefix.
                Defaults to ``BEDROCK_MODEL_ID`` env var or Llama 3.3 70B.
            region: AWS region. Defaults to ``AWS_REGION`` env var or us-east-1.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling probability.
            system_prompt: Optional system message. The Controller's prompts are
                self-contained, so this is None by default.
        """
        import boto3
        from dotenv import load_dotenv

        load_dotenv()

        self.model_id = model_id or os.getenv("BEDROCK_MODEL_ID", self.DEFAULT_MODEL_ID)
        if self.model_id not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported Bedrock model '{self.model_id}'. "
                f"Choose from: {', '.join(SUPPORTED_MODELS)}"
            )

        region = region or os.getenv("AWS_REGION", self.DEFAULT_REGION)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.system_prompt = system_prompt

        # Fall back to boto3's default credential chain (shared config, instance
        # role) when the env vars are absent, rather than forcing None.
        self.client = boto3.client(
            service_name="bedrock-runtime",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=region,
        )
        logger.info("BedrockDriver using %s in %s", self.model_id, region)

    def generate_text(self, prompt: str) -> str:
        """
        Generate a completion for the given prompt.

        Args:
            prompt: The full prompt text.

        Returns:
            The generated text, stripped of surrounding whitespace. Returns an
            empty string if the call fails.
        """
        from botocore.exceptions import ClientError

        request = {
            "modelId": f"us.{self.model_id}",
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {
                "maxTokens": self.max_tokens,
                "temperature": self.temperature,
                "topP": self.top_p,
            },
        }
        if self.system_prompt:
            request["system"] = [{"text": self.system_prompt}]

        try:
            response = self.client.converse(**request)
            return response["output"]["message"]["content"][0]["text"].strip()
        except ClientError:
            logger.exception("Bedrock converse call failed for %s", self.model_id)
            return ""


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate text via AWS Bedrock")
    parser.add_argument("prompt", type=str, help="Prompt to send")
    parser.add_argument("--model", type=str, default=None, help="Bedrock model id")
    args = parser.parse_args()

    print(BedrockDriver(model_id=args.model).generate_text(args.prompt))
