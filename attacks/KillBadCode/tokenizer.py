from abc import ABC, abstractmethod

from transformers import AutoTokenizer


class Tokenizer(ABC):
    def __init__(self, name):
        self.name = name

    @abstractmethod
    def tokenize(self, code):
        pass


class BPETokenizer(Tokenizer):
    def __init__(self, name, cache_path):
        super().__init__(name)
        self.name = name
        self.cache_path = cache_path
        self.tokenizer = AutoTokenizer.from_pretrained(self.cache_path)

    def tokenize(self, code):
        tokens = self.tokenizer.tokenize(code)
        return tokens
