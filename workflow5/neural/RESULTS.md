# Training and Held-Out Evaluation — Workflow 5

**Student:** Mohammad Zuhair AlAli
**NLP problem:** Mandarin Chinese Polyphone Disambiguation (context-dependent Grapheme-to-Phoneme).

## Dataset and splits

Official **CPP** benchmark from the g2pM research project (Park & Lee, Interspeech 2020). The dataset was copied unchanged from upstream Git commit `170526efad0a3ef9b55a9ad4579f73218f9be06c`. Its full text and Pinyin labels, hashes, and license are in `data/`.

| Split | Original examples | Eligible examples | Excluded unseen labels |
|---|---:|---:|---:|
| Train | 79,117 | 79,117 | 0 |
| Validation | 9,893 | 9,891 | 2 |
| Test (held out) | 10,254 | 10,253 | 1 |

Examples with labels absent from the **training label vocabulary** were excluded from classifier evaluation (not silently counted as correct). Model selection used validation data, and the final test was evaluated only after all five training epochs.

## Model hyperparameters

| Component | Configuration |
|---|---|
| Input | Hanzi character IDs, ±24 character context |
| Embedding | 64 dimensions |
| Encoder | Bidirectional LSTM, 64 hidden per direction |
| Classifier | Dense(128→64), tanh, dropout(0.2), Dense(64→647) |
| Vocabulary | 5,896 characters |
| Parameters | 494,215 trainable |
| Training | 5 epochs; batch size 128; Adam, lr 0.003 |
| Loss | Cross-entropy with candidate-pronunciation masking |
| Runtime | CPU, 2 threads; 152.49 seconds |
| Reproducibility | Random seed 42; official train/dev/test splits |

## Actual recorded results

| Epoch | Training loss | Validation accuracy |
|---:|---:|---:|
| 1 | 0.16005 | 95.875% |
| 2 | 0.07588 | 96.755% |
| 3 | 0.03392 | 96.593% |
| 4 | 0.01509 | 96.856% |
| 5 | 0.00613 | **96.947%** |

**Final held-out test accuracy: 97.298%** on 10,253 eligible annotated target characters.

**Majority-pronunciation baseline on the same test: 92.051%.**

**Absolute gain: 5.247 percentage points** over the train-only majority baseline.

The percentages measure **pronunciation classification for the single designated polyphonic Hanzi in each CPP sentence**. They are not full-sentence transcription accuracy or word-error rate, and should not be misrepresented as such.

## Example end-to-end hybrid inference

| Chinese input | Output Pinyin |
|---|---|
| 你好，中国！ | nǐ hǎo，zhōng guó！ |
| 银行行长来了。 | yín háng háng zhǎng lái le。 |
| 你们行吗？ | nǐ men xíng ma？ |
| 我会重来。 | wǒ huì chóng lái。 |

**Integration guardrail:** the neural model resolves standalone ambiguous characters and dictionary entries with alternative pronunciations. Verified multi-character dictionary entries retain their known reading (for example, `银行` = `yin2 hang2`) to reduce regressions. Original CC-CEDICT dictionary remains available as a lexicon-only fallback/baseline.

## Reproduce and verify

Run from `workflow5/`:

```bash
pip install -r neural/requirements.txt
python3 -m neural.train --data-dir neural/data --epochs 5 --batch-size 128
python3 -m neural.infer --text '银行行长来了。'
python3 -m unittest discover -s neural/tests -v
```

`metrics.json` contains the machine-written statistics and `checkpoints/cpp_bilstm.pt` stores actual trained tensors. No pretrained model weights were borrowed.

## Limitations

The corpus explicitly labels only one target character per sentence. Rare words, words with multiple lexicon readings, tone sandhi, and Chinese idioms can remain difficult. Complete system-level quality needs a separate fully labeled sentence G2P benchmark.

**References:** Park, K., & Lee, S. (2020). *g2pM: A Neural Grapheme-to-Phoneme Conversion Package for Mandarin Chinese Based on a New Open Benchmark Dataset.* Interspeech 2020. https://arxiv.org/abs/2004.03136

CPP data: https://github.com/kakaobrain/g2pm (Apache-2.0); CC-CEDICT: https://www.mdbg.net/chinese/dictionary?page=cc-cedict (CC BY-SA 4.0).
