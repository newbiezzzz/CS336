def find_max(pair_cnt):
    max_count = max(pair_cnt.values())
    ties = [k for k, v in pair_cnt.items() if v == max_count]
    return max(ties)

def get_max_pair(pair_cnt):
    max_pair, _ = max(pair_cnt.items(), key=lambda x: (x[1], x[0]))  # lexicographic tie-breaker
    return max_pair

pair_cnt = {
    (b'a', b'b'): 3,
    (b'b', b'c'): 3,
    (b'a', b'c'): 1
}

a = find_max(pair_cnt)     # -> (b'b', b'c')
b = get_max_pair(pair_cnt) # -> (b'b', b'c')

print(a)
print(b)