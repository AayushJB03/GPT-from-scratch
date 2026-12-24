"""A byte-level byte-pair encoder implemented with the Python standard library."""

from collections import Counter


def _merge_pair(ids: list[int], pair: tuple[int, int], token_id: int) -> list[int]:
    result = []
    index = 0
    while index < len(ids):
        if index + 1 < len(ids) and ids[index] == pair[0] and ids[index + 1] == pair[1]:
            result.append(token_id)
            index += 2
        else:
            result.append(ids[index])
            index += 1
    return result


class BPETokenizer:
    BYTE_VOCAB_SIZE = 256

    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = tuple(tuple(pair) for pair in merges)
        self.token_bytes = [bytes([token_id]) for token_id in range(self.BYTE_VOCAB_SIZE)]
        self.merge_ids = {}
        for pair in self.merges:
            token_id = len(self.token_bytes)
            if len(pair) != 2 or any(type(part) is not int or not 0 <= part < token_id for part in pair):
                raise ValueError("Each BPE merge must reference two earlier token IDs.")
            if pair in self.merge_ids:
                raise ValueError("BPE merge pairs must be unique.")
            left, right = pair
            self.merge_ids[pair] = token_id
            self.token_bytes.append(self.token_bytes[left] + self.token_bytes[right])

    @property
    def vocab_size(self) -> int:
        return len(self.token_bytes)

    @classmethod
    def from_text(cls, text: str, vocab_size: int) -> "BPETokenizer":
        if vocab_size < cls.BYTE_VOCAB_SIZE:
            raise ValueError("BPE needs a vocabulary size of at least 256.")
        ids = list(text.encode("utf-8"))
        merges = []
        for token_id in range(cls.BYTE_VOCAB_SIZE, vocab_size):
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            # For tied counts, prefer the lexicographically smaller pair.
            pair = min(counts, key=lambda pair: (-counts[pair], pair))
            if counts[pair] < 2:
                break
            merges.append(pair)
            ids = _merge_pair(ids, pair, token_id)
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            candidates = (
                (self.merge_ids[pair], pair)
                for pair in zip(ids, ids[1:])
                if pair in self.merge_ids
            )
            first_merge = min(candidates, default=None)
            if first_merge is None:
                break
            token_id, pair = first_merge
            ids = _merge_pair(ids, pair, token_id)
        return ids

    def decode(self, ids: list[int], *, errors: str = "strict") -> str:
        if any(not 0 <= token_id < self.vocab_size for token_id in ids):
            raise ValueError("BPE token ID is outside the vocabulary.")
        return b"".join(self.token_bytes[token_id] for token_id in ids).decode(
            "utf-8", errors=errors
        )

    def to_state(self) -> dict:
        return {"kind": "bpe", "merges": [list(pair) for pair in self.merges]}
