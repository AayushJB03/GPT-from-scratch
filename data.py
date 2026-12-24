"""Turn UTF-8 text into next-character prediction batches."""

from pathlib import Path

import torch

from bpe import BPETokenizer


class CharTokenizer:
    def __init__(self, characters: str):
        if not characters or len(set(characters)) != len(characters):
            raise ValueError("The vocabulary must contain unique characters.")
        self.characters = characters
        self.char_to_id = {char: index for index, char in enumerate(characters)}

    @property
    def vocab_size(self) -> int:
        return len(self.characters)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls("".join(sorted(set(text))))

    def encode(self, text: str) -> list[int]:
        try:
            return [self.char_to_id[char] for char in text]
        except KeyError as error:
            raise ValueError(f"Character {error.args[0]!r} is outside the training vocabulary.") from error

    def decode(self, ids: list[int]) -> str:
        return "".join(self.characters[index] for index in ids)

    def to_state(self) -> dict:
        return {"kind": "char", "characters": self.characters}


def tokenizer_from_checkpoint(checkpoint: dict) -> CharTokenizer | BPETokenizer:
    if "tokenizer" not in checkpoint:
        return CharTokenizer(checkpoint["characters"])
    state = checkpoint["tokenizer"]
    if state["kind"] == "char":
        return CharTokenizer(state["characters"])
    if state["kind"] == "bpe":
        return BPETokenizer(state["merges"])
    raise ValueError(f"Unsupported tokenizer: {state['kind']!r}.")


def split_corpus(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    split = len(text) * 9 // 10
    return text[:split], text[split:]


def load_corpus(
    path: Path, block_size: int, *, kind: str = "char", vocab_size: int = 288
) -> tuple[CharTokenizer | BPETokenizer, torch.Tensor, torch.Tensor]:
    train_text, val_text = split_corpus(path)
    if kind == "bpe":
        tokenizer = BPETokenizer.from_text(train_text, vocab_size)
    elif kind == "char":
        tokenizer = CharTokenizer.from_text(train_text + val_text)
    else:
        raise ValueError(f"Unsupported tokenizer: {kind!r}.")
    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
    if min(len(train_ids), len(val_ids)) <= block_size:
        raise ValueError(
            f"Both corpus splits need at least {block_size + 1} tokens "
            f"after {kind} tokenization (got {len(train_ids)} train and {len(val_ids)} validation). "
            "Use a longer corpus, fewer BPE merges, or reduce --block-size."
        )
    return tokenizer, train_ids, val_ids


def get_batch(
    ids: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(len(ids) - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size + 1)
    windows = ids[starts[:, None] + offsets].to(device)
    return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()
