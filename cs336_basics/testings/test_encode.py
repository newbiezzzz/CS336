import regex as re

vocab = {
    0: b' ', 
    1: b'a', 
    2: b'c', 
    3: b'e', 
    4: b'h', 
    5: b't', 
    6: b'th', 
    7: b' c', 
    8: b' a', 
    9: b'the', 
    10: b' at',
    11: b'<|endoftext|>'
}

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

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

# Encode an input text into a sequence of token IDs
# TODO: Given a set of vocab in init,
# Given input string is 'the cat ate'
# Split -> ['the', 'cat', ate']
# Descending vocab  priority
def encode(text: str) -> list[int]:
    special_tokens=["<|endoftext|>", "<|endoftext|><|endoftext|>"]
    chunks = split_by_special(text, special_tokens, drop_special=False)
    reverse_vocab = {v: k for k, v in vocab.items()}

    # TODO: For each word, record the matches, if there is another match, replace it
    encodings = []
    merged_wordb = []
    for chunk in chunks:
        print("Chunk: ", chunk)
        # Handle special tokens
        if chunk in special_tokens:
            # special_token encodes to bytes, and get the id
            encodings.append(reverse_vocab[chunk.encode("utf-8")])
            continue

        # Handle normal text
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
                # Example then -> merge 'he' 
                # t = w[:i] (until start) + merge + w[i+2:] (until end)
                print(type(wordb), wordb)
                wordb = wordb[:best_merge_i] + [merged] + wordb[best_merge_i+2:]

            # FIXME: Left to right merging (wrong)
            # i = 0
            # while i < len(wordb):
            #     m = wordb[i]
            #     while True:
            #         # TODO: If pair's token ...
            #         if i+1 < len(wordb) and (m + wordb[i+1]) in reverse_vocab:
            #             m = m + wordb[i+1]
            #             i = i + 1
            #             # print(m, i)
            #         else:
            #             merged_wordb.append(m)
            #             i = i + 1
            #             break

        # TODO: Do the encodings, 
        # Assumed everything is in the vocab
        for b in merged_wordb:
            if b in reverse_vocab:
                encodings.append(reverse_vocab[b])


    # Output: [9, 7, 1, 5, 10, 3]
    # return merged_wordb # ['the' 'c' 'a' 't' ' at' 'e']
    # return chunks # ['the cat ate ', '<|endoftext|>']
    return encodings 

# Decode a sequence of token IDs into text
# TODO: Decode has some problem?
def decode(ids: list[int]) -> str:
    
    byte_seq = b""
    for id_ in ids:
        if id_ in vocab:
            byte_seq += vocab[id_] # append

    return byte_seq.decode("utf-8")
    # Output: "the cat ate"

''' Main '''
if __name__ == "__main__":
    text = "the cat ate <|endoftext|>"
    encoded = encode(text)
    print(encoded)
    
    decoded = decode(encoded)
    print(decoded)

# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
# uv run cs336_basics/test_token.py  