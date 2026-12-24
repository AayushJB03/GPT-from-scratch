"""Train a GPT and save its weights, tokenizer, and configuration."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from data import get_batch, load_corpus
from model import GPT, GPTConfig


@torch.no_grad()
def validation_loss(model, ids, batch_size, batches, device, seed):
    model.eval()
    # Evaluate the same windows each time so reported losses are comparable.
    generator = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(batches):
        x, y = get_batch(ids, model.config.block_size, batch_size, device, generator)
        _, loss = model(x, y)
        losses.append(loss)
    model.train()
    return torch.stack(losses).mean().item()


def train(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    torch.manual_seed(args.seed)

    tokenizer, train_ids, val_ids = load_corpus(
        args.data, args.block_size, kind=args.tokenizer, vocab_size=args.vocab_size
    )
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
    )
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"Device: {device} | Parameters: {parameters:,} "
        f"| Tokenizer: {args.tokenizer} | Vocabulary: {config.vocab_size}"
    )
    print(f"Corpus: {len(train_ids):,} train tokens | {len(val_ids):,} validation tokens")

    baseline = validation_loss(model, val_ids, args.batch_size, args.eval_batches, device, args.seed)
    print(f"Step 0/{args.steps} | val loss {baseline:.4f}", flush=True)
    for step in range(1, args.steps + 1):
        x, y = get_batch(train_ids, config.block_size, args.batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.steps:
            val_loss = validation_loss(
                model, val_ids, args.batch_size, args.eval_batches, device, args.seed
            )
            print(
                f"Step {step}/{args.steps} | train batch loss {loss.item():.4f} "
                f"| val loss {val_loss:.4f}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(config),
            "tokenizer": tokenizer.to_state(),
            "model": model.state_dict(),
        },
        args.out,
    )
    print(f"Saved checkpoint to {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/demo.txt"), help="UTF-8 corpus")
    parser.add_argument("--tokenizer", choices=("char", "bpe"), default="char")
    parser.add_argument("--vocab-size", type=int, default=288, help="target BPE vocabulary size")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/gpt.pt"), help="checkpoint path")
    parser.add_argument("--steps", type=int, default=300, help="optimizer updates")
    parser.add_argument("--batch-size", type=int, default=16, help="windows per update")
    parser.add_argument("--block-size", type=int, default=48, help="context length in tokens")
    parser.add_argument("--n-embd", type=int, default=64, help="embedding width")
    parser.add_argument("--n-head", type=int, default=4, help="attention heads per block")
    parser.add_argument("--n-layer", type=int, default=2, help="Transformer blocks")
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--eval-interval", type=int, default=50, help="updates between evaluations")
    parser.add_argument("--eval-batches", type=int, default=8, help="batches per evaluation")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="default: CUDA when available")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_interval, args.eval_batches) < 1:
        parser.error("Steps, batch size, evaluation interval, and evaluation batches must be positive.")
    if not 0 < args.learning_rate < float("inf"):
        parser.error("Learning rate must be finite and positive.")
    try:
        train(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
