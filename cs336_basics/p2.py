# uv run cs336_basics\p2.py
'''
(a) What are some reasons to prefer training our tokenizer on UTF-8 encoded bytes, rather than
UTF-16 or UTF-32? It may be helpful to compare the output of these encodings for various
input strings.
'''
# Because the training set is in mostly in English, UTF8 is the most space efficient for English

'''
Consider the following (incorrect) function, which is intended to decode a UTF-8 byte string into
a Unicode string. Why is this function incorrect? Provide an example of an input byte string
that yields incorrect results.
'''
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])

a = decode_utf8_bytes_to_str_wrong("hello".encode("utf-8"))
print(a)
# b = decode_utf8_bytes_to_str_wrong("😀".encode("utf-8"))
# print(b)
# b = decode_utf8_bytes_to_str_wrong("こんにちは".encode("utf-8"))
# print(b)
# Answer: UTF-8 uses variable encoding, decoding bytes by bytes loses information for char that more than 1 byte

'''
(c) Give a two byte sequence that does not decode to any Unicode character(s)
'''
# Answer: For valid sequence, start of first byte must be 110, and second byte must be 10
# Any combination that does that follow the valid sequence, is considered invalid
# Example: 010xxxxx 10xxxxxx or 110xxxxx 01xxxxxx