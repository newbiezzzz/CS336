from collections import defaultdict

# --- Example "apply_merge" function ---
def apply_merge(word_bytes, merge_pair):
    """Merge all occurrences of merge_pair into a single token"""
    merged = []
    i = 0
    while i < len(word_bytes):
        if i < len(word_bytes) - 1 and (word_bytes[i], word_bytes[i+1]) == merge_pair:
            merged.append(word_bytes[i] + word_bytes[i+1])  # merge bytes
            i += 2  # skip next
        else:
            merged.append(word_bytes[i])
            i += 1
    return tuple(merged)

# --- Your update_cnt function ---
def update_cnt(word_cnt, pair_cnt, merge_pair):
    new_word_cnt = defaultdict(int)
    new_pair_cnt = defaultdict(int, pair_cnt)  # copy

    for word_bytes, cnt in word_cnt.items():
        old_pairs = list(zip(word_bytes[:-1], word_bytes[1:]))

        # Case 1: no merge pair inside word
        if merge_pair not in old_pairs:
            new_word_cnt[word_bytes] += cnt
            continue

        # Case 2: merge pair appears
        new_word = apply_merge(word_bytes, merge_pair)
        new_word_cnt[new_word] += cnt

        # decrease counts of old pairs
        for pair in old_pairs:
            new_pair_cnt[pair] -= cnt
            if new_pair_cnt[pair] == 0:
                del new_pair_cnt[pair]

        # increase counts for new pairs
        new_pairs = list(zip(new_word[:-1], new_word[1:]))
        for p in new_pairs:
            new_pair_cnt[p] += cnt

    return new_word_cnt, new_pair_cnt

def update_merge_cnt(merge_cnt, max_pair):
    new_merge_cnt = defaultdict(int)
    for word_bytes, count in merge_cnt.items():

        # word_bytes = (b' ', b'd', b'o', b'n')
        # Loop inside word_bytes
        # print(len(word_bytes)) # Number of elements
        new_word_bytes = () # Tuple
        i = 0
        n = len(word_bytes)
        while i < n:
            if i < n - 1 and (word_bytes[i], word_bytes[i + 1]) == max_pair:
                # print("Match found!")
                new_word_bytes += (b''.join(max_pair),)
                i += 2  
            else:
                new_word_bytes += (word_bytes[i],)
                i += 1
        new_merge_cnt[new_word_bytes] += count
    return new_merge_cnt

# --- Example data ---
word_cnt = {
    (b'a', b'b', b'c'): 2,
    (b'b', b'a'): 1
}

pair_cnt = defaultdict(int, {
    (b'a', b'b'): 2,
    (b'b', b'c'): 2,
    (b'b', b'a'): 1
})

merge_pair = (b'a', b'b')

# --- Run the function ---
new_word_cnt, new_pair_cnt = update_cnt(word_cnt, pair_cnt, merge_pair)

# --- Print results ---
print("New word counts:")
for w, c in new_word_cnt.items():
    print([x.decode() for x in w], ":", c)

print("\nNew pair counts:")
for p, c in new_pair_cnt.items():
    print(tuple(x.decode() for x in p), ":", c)


merge_cnt = update_merge_cnt(word_cnt, merge_pair)

# --- Print results ---
print("\ndMy wor counts:")
for w, c in merge_cnt.items():
    print([x.decode() for x in w], ":", c)