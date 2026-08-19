import boto3, os
from logging import getLogger

logger = getLogger(__name__)

class BedrockDriver:
    def __init__(self):
        self.client = boto3.client(
            service_name='bedrock-runtime',
            region_name=os.getenv('AWS_BEDROCK_REGION', 'us-east-1'),
            aws_access_key_id=os.getenv('AWS_BEDROCK_ACCESS_KEY_ID'),
            aws_secret_access_key=os.getenv('AWS_BEDROCK_SECRET_ACCESS_KEY'),
        )
        self.model_id = os.getenv(
            'AWS_BEDROCK_MODEL_ID',
            'anthropic.claude-sonnet-4-5-20251001-v1:0'
        )

    def generate_text(self, prompt: str) -> str:
        response = self.client.converse(
            modelId=self.model_id,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 4096},
        )
        return response['output']['message']['content'][0]['text']
