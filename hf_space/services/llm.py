import json
import re
import logging
from services.config import Config

logger = logging.getLogger(__name__)


def _strip_fences(text: str) -> str:
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    return match.group(1).strip() if match else text.strip()


class LLMDriver:
    """Wraps Gemini (primary) with Bedrock as fallback."""

    def __init__(self):
        self.config = Config()
        self._gemini = None
        self._bedrock = None
        self._init_gemini()
        self._init_bedrock()

    def _init_gemini(self):
        try:
            from google import genai
            self._gemini = genai.Client(api_key=self.config.GEMINI_API_KEY or None)
            logger.info("Gemini client ready.")
        except Exception as e:
            logger.warning("Gemini unavailable: %s", e)

    def _init_bedrock(self):
        if not self.config.AWS_ACCESS_KEY_ID:
            return
        try:
            import boto3
            self._bedrock = boto3.client(
                "bedrock-runtime",
                region_name=self.config.AWS_REGION,
                aws_access_key_id=self.config.AWS_ACCESS_KEY_ID,
                aws_secret_access_key=self.config.AWS_SECRET_ACCESS_KEY,
            )
            logger.info("Bedrock client ready.")
        except Exception as e:
            logger.warning("Bedrock unavailable: %s", e)

    def generate(self, prompt: str) -> str:
        if self._gemini:
            return self._gemini_generate(prompt)
        if self._bedrock:
            return self._bedrock_generate(prompt)
        raise RuntimeError("No LLM driver available. Set GEMINI_API_KEY or AWS credentials.")

    def generate_json(self, prompt: str) -> dict:
        raw = self.generate(prompt)
        return json.loads(_strip_fences(raw))

    def _gemini_generate(self, prompt: str) -> str:
        response = self._gemini.models.generate_content(
            model=self.config.GEMINI_MODEL, contents=prompt
        )
        return response.text

    def _bedrock_generate(self, prompt: str) -> str:
        import json as _json
        body = _json.dumps({
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4096,
        })
        response = self._bedrock.invoke_model(
            modelId=self.config.BEDROCK_MODEL_ID,
            body=body,
            contentType="application/json",
        )
        result = _json.loads(response["body"].read())
        return result["content"][0]["text"]
