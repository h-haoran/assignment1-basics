import heapq
from collections import defaultdict


class MaxHeapItem:
    __slots__ = ("val", "key")

    def __init__(self, val: int, key: tuple[bytes,bytes]):
        self.val = val
        self.key = key

    def __lt__(self, other: "MaxHeapItem") -> bool:
        # 1. Largest integer first (higher val evaluated as "smaller" by heap)
        if self.val != other.val:
            return self.val > other.val

        # 2. Tie-breaker: Lexicographically largest key first
        return self.key > other.key
    
    def __iter__(self):
        """Allows tuple unpacking: val, key = item"""
        yield self.val
        yield self.key

    def __repr__(self) -> str:
        return f"({self.val}, {self.key})"

def bp(b1: bytes, b2: bytes) -> tuple[bytes,bytes]:
    return tuple([b1,b2])

class BPE_Engine:
    def __init__(self, words: dict[str, int], vocab: dict[int, bytes]):
        self.vocab = vocab
        self.word_freqs: dict[tuple[bytes, ...], int] = defaultdict(int)
        self.pair_freqs: dict[tuple[bytes, bytes], int] = defaultdict(int)
        self.pair_2_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = defaultdict(set)
        self.merges:list[tuple[bytes, bytes]] = []
        for word_str, frq in words.items():
            b = word_str.encode("utf-8")
            word = tuple(b[i:i+1] for i in range(len(b)))
            self.word_freqs[word] += frq
            for i in range(1, len(b)):
                pair = tuple([b[i-1:i],b[i:i+1]])
                self.pair_freqs[pair] += frq
                self.pair_2_words[pair].add(word)
        self.heap=[MaxHeapItem(val, key) for key, val in self.pair_freqs.items()]
        heapq.heapify(self.heap)
    
    def merge(self):
        top_pair, _ = self.pop() 
        # avoid delete in iteration
        self.vocab[len(self.vocab)] = b"".join(top_pair)
        self.merges.append(top_pair)
        freq_to_update = set()
        for word in list(self.pair_2_words[top_pair]):
            # clean + merge 
            freq = self.word_freqs[word]
            pre = word[0]
            new_word = []
            for i in range(1, len(word)):
                cur_pair = bp(pre, word[i])
                old_pair = bp(word[i-1], word[i])
                self.pair_freqs[old_pair] -= freq
                if self.pair_freqs[old_pair] > 0:
                    freq_to_update.add(old_pair)
                self.pair_2_words[old_pair].discard(word)
                if cur_pair == top_pair:
                    pre = word[i-1] + word[i]
                else:
                    new_word.append(pre)
                    pre = word[i]
            new_word.append(pre)

            new_word = tuple(new_word)
            self.word_freqs[new_word] = freq
            del self.word_freqs[word]
            for i in range(1, len(new_word)):
                cur_pair = bp(new_word[i-1], new_word[i])
                self.pair_freqs[cur_pair] += freq
                self.pair_2_words[cur_pair].add(new_word)
                freq_to_update.add(cur_pair)
            
        for pair in freq_to_update:
            heapq.heappush(self.heap, MaxHeapItem(self.pair_freqs[pair], pair))

    def output(self):
        return self.vocab, self.merges

    def pop(self):
        while self.heap:
            val, key = heapq.heappop(self.heap)
            cur_val = self.pair_freqs.get(key, None)
            if cur_val is not None and val == cur_val:
                return key, cur_val
        raise IndexError("pop from empty heap")

    def print(self):
        print("word_freqs:/n")
        for k,v in self.word_freqs.items():
            print(f"Key: {k} -> Value: {v}")
        # print("pair_freqs:/n")
        # for k,v in self.pair_freqs.items():
        #     print(f"Key: {k} -> Value: {v}")
        # print("pair_2_words:/n")
        # for k,v in self.pair_2_words.items():
        #     print(f"Key: {k} -> Value: {v}")   

def main():
    # words = {"low":  5, "widest": 3, "lower": 2, "newest": 6}
    words = {"aaa": 1}
    bpe = BPE_Engine(words, {})
    for i in range(1):
        bpe.merge()
        bpe.print()

    print(bpe.output())


if __name__ == "__main__":
    main()