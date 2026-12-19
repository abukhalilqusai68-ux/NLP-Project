# Workflow 5 — Deep Learning Chinese Phonetic Guide

**Student:** Mohammad Zuhair AlAli (محمد زهير العلي)

## What is the NLP task?

Chinese **Grapheme-to-Phoneme (G2P)** maps written Hanzi to spoken **Pinyin** with tones. Many Chinese characters are polyphonic: the same character may have different pronunciations depending on the sentence. This module **trains a genuine Deep Learning model from scratch**, and combines it with the CC-CEDICT lexical converter previously added to this project.

## Neural architecture

```
Chinese sentence (Hanzi characters)
  → character index + context window (24 before / 24 after)
  → trainable character embeddings (64 dimensions)
  → bidirectional LSTM (64 hidden units per direction)
  → target character's contextual hidden state
  → fully connected layer + tanh + dropout
  → pronunciation classification (softmax)
```

Optimization uses **cross entropy + Adam**, backpropagation, a reproducible random seed and clipping. Candidate masking restricts each character to Pinyin labels observed for that character **in the training split only**.

## Real datasets

1. **CPP** (Chinese Polyphone with Pinyin): original benchmark from [g2pM](https://github.com/kakaobrain/g2pm) (Park & Lee, Interspeech 2020; upstream Apache-2.0). Official sentence splits included in `neural/data/` and data provenance plus SHA-256 in `neural/data/SOURCE.json`.
   - Train: **79,117** sentence examples.
   - Validation (dev): **9,893** examples.
   - Held-out test: **10,254** examples.
   - Each sentence has one marked polyphonic target with a reference pronunciation.
2. **CC-CEDICT** (MDBG, CC BY-SA 4.0): existing dictionary under `workflow5/data/`. Used at inference for general text and non-polyphonic characters.

No paper-trained model weights were copied. The weights under `neural/checkpoints/` come from this project's own training code. Checkpoint selection uses only **dev** accuracy, then **test** is evaluated separately once after training.

## Reproduce training from the repository

From `workflow5/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r neural/requirements.txt
python3 -m neural.train --data-dir neural/data --epochs 5 --batch-size 128
python3 -m neural.infer --text '银行行长来了。'
python3 -m neural.infer --text '音乐很好听。' --json
python3 -m unittest discover -s neural/tests -v
```

The training script outputs `neural/checkpoints/cpp_bilstm.pt`, `neural/metrics.json` and epoch metrics. The `neural.infer` module loads these weights and runs **a trainable neural network**, not just the dictionary. Python imports are compatible with the existing `trilingua_phonetic` module.

## Reading the evaluation correctly

- **CPP Test Accuracy** = correct **target polyphonic character** predictions / eligible test samples.
- **Majority baseline** = most common training pronunciation for each character, computed only from training.
- Test results **do not** establish whole-sentence G2P accuracy. No tone-sandhi model or BERT fine-tuning is claimed.
- Non-ambiguous characters and unknown neural candidates use the existing dictionary, while the trained neural model predicts eligible ambiguous characters from context.

## Files

`train.py` — dataset reader, PyTorch BiLSTM, training, held-out evaluation.

`infer.py` — trained neural inference + CC-CEDICT hybrid.

`data/` — official CPP split files, data hashes and Apache license notice.

`checkpoints/cpp_bilstm.pt` — trained weights, vocabulary and per-character label candidates.

`metrics.json` — real metrics from model training (never hand-estimated).

## Attribution

Park, K., & Lee, S. (2020). *g2pM: A Neural Grapheme-to-Phoneme Conversion Package for Mandarin Chinese Based on a New Open Benchmark Dataset*. Interspeech 2020. https://arxiv.org/abs/2004.03136

Upstream CPP data: https://github.com/kakaobrain/g2pm (Apache 2.0). Chinese lexicon: https://www.mdbg.net/chinese/dictionary?page=cc-cedict (CC BY-SA 4.0).
