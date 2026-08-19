import logging
import requests
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)


class GlobalSymbolsService:
    BASE_URL = "https://globalsymbols.com/api/v1/labels/search"

    def __init__(self, timeout: int = 10):
        self.timeout = timeout
        self.session = requests.Session()

    def search(self, query: str, symbolset: str = "arasaac", language: str = "eng", limit: int = 1) -> list[dict]:
        try:
            response = self.session.get(
                self.BASE_URL,
                params={"query": query, "symbolset": symbolset, "language": language, "limit": limit},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            logger.error("Global Symbols API error: %s", e)
            return []

    def search_and_download(self, query: str, output_path: Union[str, Path], symbolset: str = "arasaac") -> Optional[Path]:
        results = self.search(query, symbolset=symbolset)
        if not results:
            return None
        image_url = results[0].get("picto", {}).get("image_url")
        if not image_url:
            return None
        output_path = Path(output_path)
        try:
            response = self.session.get(image_url, timeout=self.timeout)
            response.raise_for_status()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(response.content)
            return output_path
        except requests.RequestException as e:
            logger.error("Failed to download symbol: %s", e)
            return None
