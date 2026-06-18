# Translation Base Class

from abc import ABC, abstractmethod

class BaseTranslation(ABC):
    @abstractmethod
    def __init__(self, config):
        pass

    @abstractmethod
    def translate_one(self, text) -> str:
        # Translate a single text input and return the translated text
        pass

    @abstractmethod
    def translate_batch(self, texts) -> list[str]:
        # Translate a batch of text inputs and return a list of translated texts
        pass