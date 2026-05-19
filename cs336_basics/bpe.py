import regex as re
from tqdm.contrib.concurrent import process_map
from collections import defaultdict
import json
import yaml

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

# regex_split is with word counting
def regex_split(chunk):
    # PAT2 = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    # pattern = re.finditer(PAT2, chunk)
    word_cnt = defaultdict(int)
    for m in PAT.finditer(chunk):
        word = m.group(0)
        word_bytes = word2bytes(word)
        if len(word_bytes)>=2:
            word_cnt[word_bytes]+=1
        pass
    return word_cnt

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
    # return tuple(bytes([b]) for b in word.encode("utf-8"))

def count_word(text):
    "Split text into word bytes using GPT2 pattern and count word bytes frequency."
    word_cnt = defaultdict(int)
    for m in PAT.finditer(text):
        word = m.group(0)
        word_bytes = word2bytes(word)
        # TODO: Why not 1?
        if len(word_bytes)>=2:
            word_cnt[word_bytes]+=1
    return word_cnt
# Example: word_cnt = {
#     (b' ', b'd', b'o', b'n'): 1,
#     (b"'", b't'): 1,
#     (b' ', b'h', b'a', b'v', b'e'): 1,
#     # ...
# }

def merge_dicts(dicts):
    merged = defaultdict(int)
    for d in dicts:
        for k, v in d.items():
            merged[k] += v
    return merged

def count_pair(word_cnt):
    pair_cnt = defaultdict(int)
    for word_bytes, count in word_cnt.items():
        # word_bytes = (b' ', b'd', b'o', b'n')
        for pair in zip(word_bytes[:-1], word_bytes[1:]):
            pair_cnt[pair] += count  # add count of the word to the pair frequency

    return pair_cnt
# Example: pair_cnt = {(b' ', b'd'): 132064, (b'd', b'o'): 40014}

def update_cnt2(merge_cnt, pair_cnt, max_pair):
    new_merge_cnt = defaultdict(int)
    new_pair_cnt = defaultdict(int, pair_cnt)
    for word_bytes, count in merge_cnt.items():

        # word_bytes = (b' ', b'd', b'o', b'n')
        # TODO: Old
        # old_pairs = list(zip(word_bytes[:-1], word_bytes[1:]))
        # TODO: Faster old_pairs creation (no slicing)
        n = len(word_bytes)
        if n < 2:
            new_merge_cnt[word_bytes] += count
            continue
        old_pairs = [(word_bytes[i], word_bytes[i + 1]) for i in range(n - 1)]

        # Just increment count if it is not in word_bytes
        if max_pair not in old_pairs:
            new_merge_cnt[word_bytes] += count
            continue
        
        # Else merge and incremenet count if in word_bytes
        new_word_bytes = () # Tuple
        i = 0
        n = len(word_bytes)
        while i < n:
            if i < n - 1 and (word_bytes[i], word_bytes[i + 1]) == max_pair:
                # print("Match found!")
                # new_word_bytes += (max_pair[0] + max_pair[1],)
                new_word_bytes += (b''.join(max_pair),)
                i += 2  
            else:
                new_word_bytes += (word_bytes[i],)
                i += 1
        
        new_merge_cnt[new_word_bytes] += count
        new_pairs = list(zip(new_word_bytes[:-1], new_word_bytes[1:]))
        # print("new_pairs", new_pairs)
        # print(new_pairs == old_pairs)

        # If only new_pair is not same as old_pair
        # Then decrement old_pair and increment new_pair
        if new_pairs != old_pairs:
            for pair in old_pairs:
                new_pair_cnt[pair] -= count
                if new_pair_cnt[pair] == 0:
                    del new_pair_cnt[pair]

            for p in new_pairs:
                new_pair_cnt[p] += count

    return new_merge_cnt, new_pair_cnt

def find_max(pair_cnt):
    max_count = max(pair_cnt.values())
    ties = [k for k, v in pair_cnt.items() if v == max_count]
    return max(ties)

def get_basic_vocab(special_tokens):
    vocab={token:bytes([token]) for token in range(256)}

    for i,token in enumerate(special_tokens):
        token_id = 256+i
        vocab[token_id] = token.encode("utf-8")
    return vocab


def run(input_path, vocab_size, special_tokens):
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    # special_tokens=["<|endoftext|>","<|endoftext|><|endoftext|>"]
    chunks = split_by_special(text, special_tokens)
    print(len(chunks))

    # TODO: Check map is faster than word_dicts = count_word(chunks)    
    # word_cnt = count_word(" ".join(chunks))
    # word_cnt = list(map(count_word, chunks))

    word_cnt = process_map(count_word, chunks, chunksize=100)
    merge_cnt = merge_dicts(word_cnt)
    pair_cnt = count_pair(merge_cnt) # -> tuples[byte]

    vocab = {
    **{i: bytes([i])     for i in range(256)},
    **{256 + i: special_tokens[i].encode("utf-8")   for i in range(len(special_tokens))}
            }
    # vocab = get_basic_vocab(special_tokens)
    base_vocab_size = len(vocab)

    n_merges = vocab_size - base_vocab_size
    merges = []
    for i in range(n_merges):
        # TODO: Instead of reconstructing pair_cnt, alter the pair_cnt (FIXED)
        # pair_cnt = count_pair(merge_cnt) # -> tuples[byte]
        max_pair = find_max(pair_cnt)
        vocab[base_vocab_size+i] = max_pair[0] + max_pair[1]
        merges.append(max_pair)
        merge_cnt, pair_cnt = update_cnt2(merge_cnt, pair_cnt, max_pair)

    # Returns: tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    return vocab, merges

def save(vocab, merges, fname):
    "Save vocab and merges to a YAML file with UTF-8 decoding for readability."
    # Convert bytes → string for readability
    vocab_serializable = {
        k: v.decode("latin-1") if isinstance(v, bytes) else v
        for k, v in vocab.items()
    }
    merges_serializable = [
        # (a.decode("utf-8", errors="replace"), b.decode("utf-8", errors="replace"))
        [a.decode("latin-1"), b.decode("latin-1")]
        for a, b in merges
    ]
    
    with open(fname, "w", encoding="utf-8") as f:
        yaml.dump(
            {"vocab": vocab_serializable, "merges": merges_serializable},
            f,
            allow_unicode=False,
            sort_keys=False
        )

def load(fname):
    "Load vocab and merges from a YAML file, converting strings back to bytes."
    with open(fname, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    
    vocab_loaded = {
        int(k): v.encode("latin-1") if isinstance(v, str) else v
        for k, v in data["vocab"].items()
    }
    merges_loaded = [
        (a.encode("latin-1"), b.encode("latin-1")) for a, b in data["merges"]
    ]
    return vocab_loaded, merges_loaded

''' Main '''
if __name__ == "__main__":
    vocab, merges = run("data/TinyStoriesV2-GPT4-valid.txt", 10000, special_tokens=["<|endoftext|>"])
    # vocab, merges = run("data/TinyStoriesV2-GPT4-valid.txt", 300, special_tokens=["<|endoftext|>"])
    print(vocab)
    print(merges)

    # Longest key
    longest_key = max(vocab, key=lambda k: len(vocab[k]))
    # print(len(vocab[longest_key]), vocab[longest_key])
    # print(list(vocab.values())[-10:])

    # # Make sure "save" file is created, else use os.makedirs
    save(vocab, merges, "save/yaml1.yaml")
    vocab2, merges2 = load("save/yaml1.yaml")

    print("\n\n\n")
    print(vocab2)
    print(merges2)

    # Compare vocab
    a = vocab == vocab2
    b = merges == merges2
    print(a, b)
    
''' Run '''
# uv run python cs336_basics/bpe.py
# uv run scalene cs336_basics/bpe.py
# uv run pytest tests/test_train_bpe.py
# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main