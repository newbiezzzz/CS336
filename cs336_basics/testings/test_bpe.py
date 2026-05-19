from collections import defaultdict

word_cnt = defaultdict(int)
word_cnt = {"low": 5, "lower": 2, "widest": 3, "newest": 6}

# convert each string key into a tuple of bytes
# word_cnt = {tuple(k.encode("utf-8")): v for k, v in word_cnt.items()}
# word_cnt = {tuple(bytes([c]) for c in k.encode("utf-8")): v for k, v in word_cnt.items()}
converted = {}
for k, v in word_cnt.items():
    key_tuple = tuple(bytes([c]) for c in k.encode("utf-8"))
    converted[key_tuple] = v

word_cnt = defaultdict(int, converted)

def merge_dicts(dicts):
    merged = defaultdict(int)
    for d in dicts:
        for k, v in d.items():
            merged[k] += v
    return merged

def count_pair(word_cnt):
    pair_cnt = defaultdict(int)

    for word_bytes, count in word_cnt.items():
        # zip successive pairs: (b' ', b'd'), (b'd', b'o'), (b'o', b'n')
        # print(word_bytes) # (b' ', b'd', b'o', b'n')
        # print(type(word_bytes)) # tuple
        for pair in zip(word_bytes[:-1], word_bytes[1:]):
            pair_cnt[pair] += count  # add count of the word to the pair frequency

    return pair_cnt

def update_cnt2(merge_cnt, pair_cnt, max_pair):
    new_merge_cnt = defaultdict(int)
    new_pair_cnt = defaultdict(int, pair_cnt)
    for word_bytes, count in merge_cnt.items():

        # word_bytes = (b' ', b'd', b'o', b'n')
        # Loop inside word_bytes
        old_pairs = list(zip(word_bytes[:-1], word_bytes[1:]))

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


# ------------------------------- Ans ---------------------------
# ------------------------------- Ans ---------------------------
def apply_merge(word_bytes,merge):
    merged = merge[0]+merge[1]
    i = 0
    new_word_bytes = []
    while i < len(word_bytes):
        # Check for match
        if i < len(word_bytes) - 1 and word_bytes[i] == merge[0] and word_bytes[i+1] == merge[1]:
            new_word_bytes.append(merged)
            i += 2
        else:
            new_word_bytes.append(word_bytes[i])
            i += 1
    return tuple(new_word_bytes)

def update_cnt(word_cnt,pair_cnt, merge_pair):

    new_word_cnt = defaultdict(int) # Empty
    new_pair_cnt = defaultdict(int, pair_cnt) # copy with defaultdict

    for word_bytes, cnt in word_cnt.items():

        #----------for word cnt ---------------

        old_pairs = list(zip(word_bytes[:-1], word_bytes[1:]))

        # Keep the original count if the merge not appear in the key
        if merge_pair not in old_pairs:
            new_word_cnt[word_bytes]+=cnt
            continue

        # Use updated key if merge appear
        new_word = apply_merge(word_bytes,merge_pair)
        new_word_cnt[new_word]+=cnt

        #--------for pair cnt ----------------

        # Decrease all old pair counts
        for pair in old_pairs:
            new_pair_cnt[pair]-=cnt
            if new_pair_cnt[pair] ==0:
                del new_pair_cnt[pair]

        # Count new pairs in the new word
        new_pairs = list(zip(new_word[:-1], new_word[1:]))
        for p in new_pairs:
            new_pair_cnt[p] += cnt

    return new_word_cnt,new_pair_cnt
# ------------------------------- Ans end ---------------------------
# ------------------------------- Ans end ---------------------------


pair_cnt2 = count_pair(word_cnt)

for i in range(2):
    print("word_cnt", word_cnt)
    pair_cnt = count_pair(word_cnt)
    print("pair_cnt", pair_cnt)
    max_pair = find_max(pair_cnt)
    print("best_pair", max_pair)
    word_cnt, pair_cnt = update_cnt2(word_cnt, pair_cnt, max_pair)
