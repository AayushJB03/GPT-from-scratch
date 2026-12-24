"""Compare character and BPE checkpoints on the same held-out text."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from bpe import BPETokenizer
from data import CharTokenizer, split_corpus, tokenizer_from_checkpoint
from model import GPT, GPTConfig


@torch.inference_mode()
def validation_nats(model: GPT, prefix_ids: list[int], target_ids: list[int]) -> float:
    """Sum next-token negative log likelihood over every target exactly once."""
    if not prefix_ids or not target_ids:
        raise ValueError("Validation scoring requires a prefix and at least one target.")
    block_size = model.config.block_size
    prefix = prefix_ids[-block_size:]
    ids = torch.tensor(prefix + target_ids, dtype=torch.long)
    nats = 0.0

    # Score the opening targets whose available context is shorter than a full block.
    short_length = min(block_size - 1, len(ids) - 1)
    if short_length >= len(prefix):
        logits, _ = model(ids[:short_length].unsqueeze(0))
        nats += F.cross_entropy(
            logits[0, len(prefix) - 1 :], ids[len(prefix) : short_length + 1], reduction="sum"
        ).item()

    # Every later target is the last element of exactly one full-context window.
    if len(ids) > block_size:
        windows = ids.unfold(0, block_size + 1, 1)
        for batch in windows.split(64):
            logits, _ = model(batch[:, :-1])
            nats += F.cross_entropy(logits[:, -1], batch[:, -1], reduction="sum").item()
    return nats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/demo.txt"), help="original UTF-8 corpus")
    parser.add_argument("--char-checkpoint", type=Path, required=True)
    parser.add_argument("--bpe-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))

    try:
        train_text, val_text = split_corpus(args.data)
        if not train_text or not val_text:
            raise ValueError("Both corpus splits need at least one character.")
        prefix = train_text[-1]
        val_bytes = len(val_text.encode("utf-8"))

        char_checkpoint = torch.load(args.char_checkpoint, map_location="cpu", weights_only=True)
        bpe_checkpoint = torch.load(args.bpe_checkpoint, map_location="cpu", weights_only=True)
        char_config = GPTConfig(**char_checkpoint["config"])
        bpe_config = GPTConfig(**bpe_checkpoint["config"])
        if replace(char_config, vocab_size=bpe_config.vocab_size) != bpe_config:
            raise ValueError("Checkpoints must use the same context length, width, heads, and layers.")

        rows = []
        for label, checkpoint, config, tokenizer_type in (
            ("Char", char_checkpoint, char_config, CharTokenizer),
            ("BPE", bpe_checkpoint, bpe_config, BPETokenizer),
        ):
            tokenizer = tokenizer_from_checkpoint(checkpoint)
            if not isinstance(tokenizer, tokenizer_type):
                raise ValueError(f"The {label} checkpoint uses the wrong tokenizer.")
            targets = tokenizer.encode(val_text)
            model = GPT(config).eval()
            model.load_state_dict(checkpoint["model"])
            nats = validation_nats(model, tokenizer.encode(prefix), targets)
            rows.append((
                label,
                tokenizer.vocab_size,
                len(targets),
                val_bytes / len(targets),
                config.block_size * len(val_text) / len(targets),
                nats / (math.log(2) * val_bytes),
            ))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Validation: {len(val_text)} characters, {val_bytes} UTF-8 bytes")
    print(f"Context: {char_config.block_size} tokens")
    print("| Tokenizer | Vocabulary | Val tokens | Bytes/token | Est. chars/context | Val bits/byte |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for label, size, tokens, bytes_per_token, chars_per_context, bits_per_byte in rows:
        print(
            f"| {label} | {size} | {tokens} | {bytes_per_token:.2f} | "
            f"{chars_per_context:.1f} | {bits_per_byte:.3f} |"
        )


if __name__ == "__main__":
    main()
