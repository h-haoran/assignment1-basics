import os
from typing import BinaryIO
from collections import Counter
import regex as re
from cs336_basics import bpe_engine

# pattern to find word
PAT =  re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
BYTE_TABLE = tuple(bytes([i]) for i in range(256))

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
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def pretokenize_chunk(
    text: str, special_tokens: list[str]
) -> Counter[bytes]:
    """Pre-tokenizes a text chunk into {pretoken_bytes: count}."""
    if special_tokens:
        escaped = [
            re.escape(tok)
            for tok in sorted(special_tokens, key=len, reverse=True)
        ]
        chunks = re.split("|".join(escaped), text)
    else:
        chunks = [text]

    # Count strings first (Counter.update uses a C fast-path), then UTF-8 encode
    # once per unique pre-token instead of once per occurrence.
    str_counts: Counter[str] = Counter()
    for chunk in chunks:
        str_counts.update(match.group() for match in PAT.finditer(chunk))

    return Counter({tok.encode("utf-8"): count for tok, count in str_counts.items()})


with open("/Users/haoranh/code/cs336/assignment1-basics/data/owt_valid.txt", "rb") as f:
    num_processes = 4
    boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
    print(boundaries)
    # The following is a serial implementation, but you can parallelize this
    # by sending each start/end pair to a set of processes.
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        # Run pre-tokenization on your chunk and store the counts for each pre-token
        words_dict = pretokenize_chunk(chunk, special_tokens=["<|endoftext|>"])
        merger = bpe_engine.BPE_Engine(words_dict)                              
        



# def train_bpe(
#     input_path: str,
#     vocab_size: int,
#     special_tokens: list[str]
# ) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
#     with open(input_path, "rb") as f:
#         num_processes = 4
#         boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
#         print(boundaries)
#         # The following is a serial implementation, but you can parallelize this
#         # by sending each start/end pair to a set of processes.
#         for start, end in zip(boundaries[:-1], boundaries[1:]):
#             f.seek(start)
#             chunk = f.read(end - start).decode("utf-8", errors="ignore")
#             # Run pre-tokenization on your chunk and store the counts for each pre-token
#             print(pretokenize_chunk(chunk, special_tokens))
                                       
    

#     # Vocabulary initialization
#     vocab = {i: bytes([i]) for i in range(256)}
#     for i, s_t in range(special_tokens):
#         vocab[vocab_size + i] = special_tokens.encode("utf-8") 
    

#     text: str
#     nMerges: int
#     word_freqs: dict[tuple[bytes, ...], int] = {}
#     pair_freqs: dict[tuple[bytes, bytes], int] = {}
    

#     pair_to_word: dict[tuple[bytes,bytes], tuple[bytes, ...]] # which words contains the pair

#     for word in re.finditer(PAT, text):
#         b = word.encode("utf-8")

#         for i in range(1, b.size()):
#             pair_to_word[(b[i-1],b[i])] += 1 



#    # Merge

    

