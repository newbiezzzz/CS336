from typing import Iterable, Iterator

class ToyTokenizer:
    def __init__(self):
        # pretend vocab mapping
        self.vocab = {
            "hello": 1,
            "world": 2,
            "this": 3,
            "is": 4,
            "a": 5,
            "test": 6,
            "<unk>": 0,  # unknown token
        }

    def encode(self, text: str) -> list[int]:
        """Tokenize by splitting words"""
        words = text.strip().lower().split()
        return [self.vocab.get(w, self.vocab["<unk>"]) for w in words]

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Lazily encode text lines"""
        for chunk in iterable:
            ids = self.encode(chunk)
            for i in ids:
                yield i

tokenizer = ToyTokenizer()

# Array of strings
lines = [
    "Hello world",
    "This is a test",
    "Unknown token here"
]

# Lazy encoding
for token_id in tokenizer.encode_iterable(lines):
    print(token_id)
