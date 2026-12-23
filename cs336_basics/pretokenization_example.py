import os
import multiprocessing as mp
from typing import BinaryIO
from collections import Counter
import regex as re
from cs336_basics import bpe_engine

# pattern to find word
PAT =  re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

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
    text: str, special_tokens: list[str], counter: Counter[str]
):
    """Pre-tokenizes a text chunk and accumulates {pretoken_str: count} into counter."""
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
    for chunk in chunks:
        counter.update(match.group() for match in PAT.finditer(chunk))

def _pretokenize_slice(
    args: tuple[str, int, int, list[str]],
) -> Counter[str]:
    """Top-level worker: reads [start, end) from disk and returns local pre-token counts."""
    input_path, start, end, special_tokens = args
    counter: Counter[str] = Counter()
    if start >= end:
        return counter

    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")

    pretokenize_chunk(chunk, special_tokens, counter)
    return counter

def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # Vocabulary initialization
    vocab = {i: bytes([i]) for i in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")

    with open(input_path, "rb") as f:
        num_processes = os.cpu_count() or 4
        boundaries: list[int] = []
        if len(special_tokens) == 0:
            f.seek(0, os.SEEK_END)
            file_size = f.tell()
            f.seek(0)
            boundaries = [0, file_size] 
        else:
            boundaries = find_chunk_boundaries(f, num_processes, special_tokens[0].encode("utf-8"))
    tasks = [(input_path, start, end, special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
        if start < end
    ]

    words_dict: Counter[str] = Counter()
    if len(tasks) <= 1:
        # Fast path: skip process-spawn overhead when there is only 1 chunk (e.g. corpus.en)
        for task in tasks:
            words_dict.update(_pretokenize_slice(task))
    else:
        workers = min(num_processes, len(tasks))
        with mp.Pool(processes=workers) as pool:
            for chunk_counts in pool.imap_unordered(_pretokenize_slice, tasks):
                words_dict.update(chunk_counts)

    # Merge
    bpe = bpe_engine.BPE_Engine(words_dict, vocab)
    n_merges = vocab_size - len(vocab)
    assert n_merges >= 0
    for i in range(n_merges):
        bpe.merge()   
    return bpe.output()