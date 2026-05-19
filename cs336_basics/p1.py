# uv run .\cs336_basics\p1.py
print(chr(0))
print(repr(chr(0)))

a = "this is a test" + chr(0) + "string"
print(a)

test_string = "hello! こんにちは!"
utf8_encoded = test_string.encode("utf-8")
print(utf8_encoded) #hello is not encoded?

# Python test comparing UTF encodings
text = "AΩ😀"  # Latin, Greek, and emoji
for encoding in ["utf-8", "utf-16", "utf-32"]:
    encoded = text.encode(encoding)
    print(f"{encoding.upper():7}: {encoded} (len={len(encoded)})")
