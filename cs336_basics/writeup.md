# 2 Byte-Pair Encoding (BPE) Tokenizer
## 2.1 The Unicode Standard
```
>>> chr(0)
'\x00'
>>> repr(chr(0))
"'\\x00'"

>>> print("this is a test" + chr(0) + "string")
this is a teststring
>>> "this is a test" + chr(0) + "string"
'this is a test\x00string'

```
when print chr(0) does not show up.
\0 null character is used for string termination
## 2.2 Unicode Encodings
1 byte = 8bits (range 0-255, 2^8 = 256)
(a) 

Input String	UTF-8 (Hex Bytes)	UTF-16LE (Hex Bytes)	UTF-32LE (Hex Bytes)
"A" (ASCII)	41 (1 byte)	41 00 (2 bytes)	41 00 00 00 (4 bytes)
"cat" (ASCII Word)	63 61 74 (3 bytes)	63 00 61 00 74 00 (6 bytes)	63 00 00 00 61 00 00 00 74 00 00 00 (12 bytes)
"é" (Latin-1 Supplement)	C3 A9 (2 bytes)	E9 00 (2 bytes)	E9 00 00 00 (4 bytes)
"中" (CJK / Mandarin)	E4 B8 AD (3 bytes)	2D 4E (2 bytes)	2D 4E 00 00 (4 bytes)
"😀" (Emoji)	F0 9F 98 80 (4 bytes)	3D D8 00 DE (4 bytes, surrogate pair)	00 F6 01 00 (4 bytes)
- The vocab size
- In UTF-16 and UTF-32, ASCII text (which forms the vast majority of web corpora and code) is heavily padded with null bytes (0x00).
- Transformer context windows are finite and compute scales quadratically with sequence length.

(b)
a unicode char might contain more than one byte where the byte cannot be parsed by itself

(c)
[Lead Byte] ───► Read top bits:
                 ├─ Starts with 0     ──► Read 0 more bytes (Done: 1-byte char)
                 ├─ Starts with 110   ──► Read 1 more byte  (Verify starts with 10)
                 ├─ Starts with 1110  ──► Read 2 more bytes (Verify both start with 10)
                 ├─ Starts with 11110 ──► Read 3 more bytes (Verify all start with 10)
```
11110000 10101010
data = b"\xf0\xaa"
data = bytes([0b11110000, 0b10101010])
>>> data.decode("utf-8")
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
    data.decode("utf-8")
    ~~~~~~~~~~~^^^^^^^^^
UnicodeDecodeError: 'utf-8' codec can't decode bytes in position 0-1: unexpected end of data
```

## 2.3 Subword Tokenization
BPE: a compression algorithm that iteratively replaces (“merges”) the 
most frequent pair of bytes with a single, new unused index. Note that this algorithm adds subword 
tokens to our vocabulary to maximize the compression of our input sequences—if a word occurs in our 
input text enough times, it’ll be represented as a single subword unit.

A byte-level BPE tokenizer, where the vocabulary items are bytes or merged 
sequences of bytes, which give us the best of both worlds in terms of out-of-vocabulary handling and 
manageable input sequence lengths

## 2.4 BPE Tokenizer Training
