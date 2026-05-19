from .bpe import load, run # same namings with adapters, may cause problem in pytest
from typing import Iterable, Iterator
import regex as re
import yaml

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

# -------------------------Functions from bpe.py -----------------------
def split_by_special(
        text: str, 
        special_tokens: list[str], 
        drop_special=True,
        ) -> list[str]:
    
    if not special_tokens:
        return [text]

    # Sort by descending length to prioritize longer tokens (e.g., "<|endoftext|><|endoftext|>" before "<|endoftext|>")
    special_tokens = sorted(special_tokens, key=len, reverse=True)

    pattern = "|".join(re.escape(tok) for tok in special_tokens)
    if not drop_special: pattern = f"({pattern})" 

    pattern = re.compile(pattern)
    chunks = pattern.split(text)
    return [c for c in chunks if c]  # remove empty strings

def word2bytes(word: str):
    encoded = word.encode("utf-8")
    byte_list = []
    for b in encoded:
        one_byte = bytes([b]) 
        byte_list.append(one_byte)
    return tuple(byte_list)

# -------------------------Functions from bpe.py -----------------------


# ------------------------ Tokenizer class -----------------------
class Tokenizer:
    # Input
    def __init__(
                self,
                vocab: dict[int, bytes],
                merges: list[tuple[bytes, bytes]],
                special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab
        self.merges = set(merges) # hash table
        self.special_tokens = special_tokens or [] 
    
    # Paths
    @classmethod
    def from_files(
            cls, 
            filepath: str, 
            special_tokens: list[str] | None = None
    ):
        "Load vocab and merges from a YAML file, converting strings back to bytes."
        with open(filepath, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        vocab_loaded = {
            int(k): v.encode("latin-1") if isinstance(v, str) else v
            for k, v in data["vocab"].items()
        }
        merges_loaded = [
            (a.encode("latin-1"), b.encode("latin-1")) for a, b in data["merges"]
        ]
        return cls(vocab_loaded, merges_loaded, special_tokens)
    
    # Encode an input text into a sequence of token IDs
    def encode(self, text: str) -> list[int]:
        chunks = split_by_special(text, self.special_tokens, drop_special=False)
        reverse_vocab = {v: k for k, v in self.vocab.items()}

        # TODO: For each word, record the matches, if there is another match, replace it
        encodings = []
        # merged_wordb = [] # TODO: This is wrong, because it keeps accumulate
        for chunk in chunks:
            # Handle special tokens
            if chunk in self.special_tokens:
                # special_token encodes to bytes, and get the id
                encodings.append(reverse_vocab[chunk.encode("utf-8")])
                continue

            # Handle normal text
            merged_wordb = [] # TODO: Find out why is this correct
            words = PAT.findall(chunk)
            for word in words:
                wordb = list(word2bytes(word)) # Convert to list for easy merge later

                # TODO: In one word_byte merge loop
                while True:
                    min_token_id = float('inf') # No need to import math header
                    best_merge_i = -1
                    # Check to best merge id
                    for i in range(len(wordb) - 1): # until -1 because i+1
                        combined = (wordb[i] + wordb[i + 1])
                        if combined in reverse_vocab:
                            token_id = reverse_vocab.get(combined)
                            if token_id < min_token_id:
                                min_token_id = token_id
                                best_merge_i = i
                                merged = combined
                
                    # Stop if no merge is possible
                    if best_merge_i == -1:
                        # Append into the merged_wordb
                        for w in wordb:
                            merged_wordb.append(w)
                        break

                    # Perform the merge
                    # Example 'then' -> merge 'he' 
                    # t = w[:i] (until start) + merge + w[i+2:] (until end)
                    wordb = wordb[:best_merge_i] + [merged] + wordb[best_merge_i+2:]

            # Append encodings
            for b in merged_wordb:
                if b in reverse_vocab:
                    encodings.append(reverse_vocab[b])

        return encodings 
    
    # Given an iterable of strings (e.g., a Python file handle), return a generator that lazily yields token IDs. 
    # This is required for memory-efficient tokenization of large files that we cannot directly load into memory
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            yield from self.encode(chunk)
            # yield self.encode(chunk) # # gives self.encode(chunk) instead of one element  
    
    # Decode a sequence of token IDs into text
    def decode(self, ids: list[int]) -> str:
        byte_seq = b""
        for id_ in ids:
            if id_ in self.vocab:
                byte_seq += self.vocab[id_] # append

        return byte_seq.decode("utf-8", errors='replace')

# --------------------Tokenizer class -----------------------

''' Main '''
if __name__ == "__main__":
    special_tokens=["<|endoftext|>"]
    # vocab, merges = run("data/TinyStoriesV2-GPT4-valid.txt", 300, special_tokens=special_tokens)

    # vocab, merges = load("save/yaml1.yaml")
    # tokenizer = Tokenizer(vocab, merges, special_tokens)

    tokenizer = Tokenizer.from_files("save/yaml1.yaml", special_tokens)

    text = "the cat <|endoftext|> ate"
    encodings = tokenizer.encode(text)
    print(encodings)
    decodings = tokenizer.decode(encodings)
    print(decodings)

# uv run -m cs336_basics.tokenizer
# uv run pytest tests/test_tokenizer.py
# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
