# GPT from Scratch

Train a small character-level GPT on a plain-text file, then use it to continue a prompt. The project implements the decoder, causal attention, training loop, and sampling in Python and PyTorch. Training starts with randomly initialized weights.

## Quick start

Run these commands from the repository root with Python 3.10 or newer.

```bash
git clone https://github.com/AayushJB03/GPT-from-scratch.git
cd GPT-from-scratch
python -m venv .venv
```

Activate the environment with the command for your shell.

| Shell | Command |
| --- | --- |
| PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Bash or Zsh | `source .venv/bin/activate` |

Install PyTorch and run the demo.

```bash
python -m pip install -r requirements.txt
python train.py --device cpu
python sample.py --device cpu --prompt "Mira " --max-new-tokens 120 --top-k 8
```

The default run makes 300 optimizer updates and saves `checkpoints/gpt.pt`. It reports a validation baseline at step zero and prints training and validation losses every 50 updates. The bundled corpus is an original, deliberately repetitive set of short scenes. It lets you see the model learn the spelling and sentence patterns in a small example. Installing dependencies requires network access. Training and sampling run locally with no downloads.

In one CPU run, the 106,240-parameter model's validation loss fell from 3.3182 to 0.1453. The first sentence from the sample command was “Mira crossed the orchard at noon. She carried a red lantern and a small notebook.”

For a quick check of checkpoint creation and loading, use this two-step run.

```bash
python train.py --device cpu --steps 2 --out checkpoints/smoke.pt
python sample.py --device cpu --checkpoint checkpoints/smoke.pt --prompt "Mira " --max-new-tokens 20
```

## How it works

1. **Tokenize.** Each distinct Unicode character in the corpus gets an integer ID in sorted order. Spaces, punctuation, and newlines are tokens too.
2. **Batch.** Split the text in order into 90% training and 10% validation. Sample windows within each split. A window such as `cat!` produces input `cat` and target `at!`.
3. **Embed.** Add a learned character embedding to a learned position embedding at every position. A batch of IDs shaped `[batch, time]` becomes `[batch, time, embedding_width]`.
4. **Attend.** Project the embeddings into queries, keys, and values. Each head computes query–key dot products scaled by the square root of its head width. A lower-triangular mask removes future positions before softmax. The attention weights mix the values, and a final projection combines the heads.
5. **Transform.** Each block applies layer normalization before attention and before a two-layer GELU feed-forward network. Residual connections add the result of each sublayer back to its input.
6. **Predict and train.** A final layer norm and linear projection produce vocabulary logits shaped `[batch, time, vocab_size]`. Cross-entropy compares each position with its next-character target. Backpropagation computes gradients and AdamW updates the weights.
7. **Generate.** Use the final position's logits to sample one character, append it to the prompt, and repeat. Each step feeds the model only the last `block_size` characters, while the script prints the complete prompt and continuation.

Validation uses the same randomly selected batches at each evaluation. A lower validation loss means the model assigns more probability to the held-out next characters. The demo intentionally repeats patterns across splits, so its loss is best used to check that the training loop learns.

## Train on your own text

```bash
python train.py --data path/to/corpus.txt --steps 1000 --out checkpoints/custom.pt
python sample.py --checkpoint checkpoints/custom.pt --prompt "Your prompt" --temperature 0.9
```

Use a UTF-8 file. Each split needs at least `block_size + 1` characters, which means at least 481 total characters with the default context. A longer corpus gives training and validation more distinct windows. Use only characters that appear in the corpus when supplying a prompt, including the correct case and punctuation. An unfamiliar character produces an error that names the character.

| Setting | Default | What it controls |
| --- | --- | --- |
| `--steps` | 300 | AdamW updates |
| `--batch-size` | 16 | Windows per update |
| `--block-size` | 48 | Context in characters |
| `--n-embd` | 64 | Embedding width, divisible by the head count |
| `--n-head` | 4 | Attention heads per block |
| `--n-layer` | 2 | Transformer blocks |
| `--learning-rate` | 0.003 | AdamW learning rate |
| `--device` | Automatic | CUDA when available, CPU otherwise |
| `--seed` | 42 | Random initialization, batching, or sampling |

Sampling defaults to 120 new characters and a temperature of 0.8. Lower temperatures concentrate probability on higher-scoring characters. Use `--top-k` to restrict each draw to the highest-scoring candidates. Run `python train.py --help` and `python sample.py --help` for all options. On custom corpora without a newline, supply an explicit prompt.

The checkpoint stores model weights, architecture settings, and the exact character-to-ID ordering. You can generate from it without the source corpus. The training script writes the final checkpoint to `--out`, replacing any file at that path. Run training again to start from fresh weights. Checkpoints are intended for inference and contain no optimizer state.

## Repository layout

| File | Role |
| --- | --- |
| `model.py` | Embeddings, causal self-attention, Transformer blocks, and generation |
| `data.py` | Character tokenizer, train/validation split, and shifted batches |
| `train.py` | Training and validation loop with checkpoint export |
| `sample.py` | Checkpoint loading and prompt continuation |
| `data/demo.txt` | Bundled plain-text corpus |
| `requirements.txt` | PyTorch dependency |

Attention here materializes a square matrix for each head, so memory use grows quadratically with context length. Sampling recomputes the model over the current window for each new character. This keeps both paths short enough to read in `model.py`.
