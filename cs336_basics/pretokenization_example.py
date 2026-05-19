import os
from typing import BinaryIO
# from multiprocessing import Pool
from multiprocessing.pool import ThreadPool as Pool
import cProfile
import pstats
import regex as re
import itertools
from tqdm.contrib.concurrent import process_map
from collections import defaultdict


PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            # If found
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    # Examples: [0, 250, 500, 1000]
    return sorted(set(chunk_boundaries))

def regex_split(chunk):
    # Use regex split 
    PAT2 = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    word_cnt = defaultdict(int)
    pattern = re.finditer(PAT2, chunk)
    return pattern
    # for m in pattern:
    #     word = m.group(0)
    #     word_bytes = word2bytes(word)
    #     if len(word_bytes)>=2:
    #         word_cnt[word_bytes]+=1
    #     pass
    # return word_cnt

def decode_chunk(chunk):
    chunk = chunk.decode("utf-8", errors="ignore")
    return regex_split(chunk)


# ------------------------------ Copied--------------------------
# ------------------------------ Copied--------------------------

def read_text(input_path):
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    return text
 
def split_by_special(text, special_tokens, drop_special=True):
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
    # tuple of 1-byte bytes objects; consistent with your original representation
    return tuple(bytes([b]) for b in word.encode("utf-8")) # Why tuples?

def count_word(text):
    "Split text into word bytes using GPT2 pattern and count word bytes frequency."
    word_cnt = defaultdict(int)
    for m in PAT.finditer(text):
        word = m.group(0)
        word_bytes = word2bytes(word)
        if len(word_bytes)>=2:
            word_cnt[word_bytes]+=1
        pass
    return word_cnt

# ------------------------------ Copied--------------------------
# ------------------------------ Copied--------------------------

def run_serial():
    profiler = cProfile.Profile()
    profiler.enable()
    num_processes = 4
    results = []
    with open("data/TinyStoriesV2-GPT4-valid.txt", "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            results.append(regex_split(chunk))

    profiler.disable()

    stats = pstats.Stats(profiler)
    stats.sort_stats(pstats.SortKey.TIME)
    print("\n=== Serial Profiling Stats ===")
    stats.print_stats(5)
    return results

def run_parallel():
    profiler = cProfile.Profile()
    profiler.enable()

    # with open("data/TinyStoriesV2-GPT4-valid.txt", "rb") as f:
    #     num_processes = 4
    #     boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
    #     chunks = []
    #     for start, end in zip(boundaries[:-1], boundaries[1:]):
    #         f.seek(start)
    #         # chunks = f.read(end - start).decode("utf-8", errors="ignore")
    #         chunks.append(f.read(end - start))

    # results = []
    # num_processes = min(4, len(chunks))
    # with Pool(processes=num_processes) as pool:
    #     # results = pool.map(decode_chunk, chunks) #appended result
    #     # results = pool.map(regex_split, chunks)
    #     pass


    input_path='data/TinyStoriesV2-GPT4-valid.txt'
    special_tokens=["<|endoftext|>","<|endoftext|><|endoftext|>"]
    text = read_text(input_path) # -> str
    chunks = split_by_special(text,special_tokens) # -> list
    chunks = " ".join(chunks) # convert list to str
    # results = process_map(count_word, chunks, chunksize=1)
    # results = process_map(regex_split, chunks, chunksize=1)
    results = regex_split(chunks)

    with Pool(processes=4) as pool:
        # results = pool.map(regex_split, chunks, chunksize=1) #8s regex split
        # results = pool.map(count_word, chunks)
        pass

    # if len(chunks) < 4: word_dicts = list(map(count_word, chunks))
    # else: word_dicts = process_map(count_word, chunks, chunksize=1)

    profiler.disable()
    stats = pstats.Stats(profiler)
    stats.sort_stats(pstats.SortKey.CUMULATIVE)
    stats.print_stats(15)
    # return word_dicts
    return results

''' Main '''
if __name__ == "__main__":
    r2 = [run_parallel()]
    r1 = run_serial()

    # Combine iterators into one sequence
    r1 = itertools.chain.from_iterable(r1)
    r2 = itertools.chain.from_iterable(r2)

    N = 60
    tokens1 = [m.group() for m in itertools.islice(r1, N)]
    tokens2 = [m.group() for m in itertools.islice(r2, N)]

    print("First few tokens (r1):", tokens1)
    print("First few tokens (r2):", tokens2)
    print("Equal?", tokens1 == tokens2)

'''
----------------------- Code End here ------------------------------------
----------------------- Code End here ------------------------------------
'''

''' Example '''
# PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
# text = "I am a cat"
# for match in re.finditer(PAT, text):
#     print(repr(match.group()), "→ span:", match.span())
# 'I' → span: (0, 1)
# ' am' → span: (1, 4)
# ' a' → span: (4, 6)
# ' cat' → span: (6, 10)

''' run program '''
# uv run .\cs336_basics\pretokenization_example.py

