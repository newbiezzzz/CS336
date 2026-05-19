# Example: merging "the" with visual steps, token IDs, min_token_id, and best_pair_idx

# Step 1: Inputs
word_bytes = [b't', b'h', b'e']  # The word "the"
merges_set = {
    (b't', b'h'),  # allow "t"+"h"
    (b'th', b'e')  # allow "th"+"e"
}
vocab_to_id = {
    b'th': 1,
    b'the': 2
}

# Step 2: Merge function with extra debug info
def apply_merges_verbose_debug(word_bytes, merges_set, vocab_to_id):
    word_bytes = list(word_bytes)
    
    step = 0
    while True:
        min_token_id = float('inf')
        best_pair_idx = -1
        merged = None

        # Find the best pair to merge
        # TODO: Understand this
        for i in range(len(word_bytes) - 1):
            # pair = (word_bytes[i], word_bytes[i + 1])
            combined = (word_bytes[i] + word_bytes[i + 1])
            # if pair in vocab_to_id:
            if combined in vocab_to_id:
                # combined = pair[0] + pair[1]
                token_id = vocab_to_id.get(combined)
                if token_id is not None and token_id < min_token_id:
                    min_token_id = token_id
                    best_pair_idx = i
                    merged = combined
        
        # Stop if no merge is possible
        if best_pair_idx == -1:
            break

        # Perform the merge
        print("word-bytes before", word_bytes)
        word_bytes = word_bytes[:best_pair_idx] + [merged] + word_bytes[best_pair_idx + 2:]
        print("word-bytes after", word_bytes)

        step += 1
    
    return word_bytes

# Step 3: Run and print result
result = apply_merges_verbose_debug(word_bytes, merges_set, vocab_to_id)
print("\nFinal result:", result)
print("Final token IDs:", [vocab_to_id[b] for b in result])
