# Chinese Pinyin — NLP Project

My task is **Workflow 5: Chinese Phonetic Guide**. The program takes Chinese text and shows how to pronounce it using Pinyin.

I used a **BiLSTM** model for Chinese characters that can have different pronunciations depending on the sentence. For other words, I used the CC-CEDICT dictionary.

## Data

- **CPP dataset** from g2pM: 79,117 training sentences, 9,893 validation sentences, and 10,254 test sentences.
- **CC-CEDICT dictionary**: Chinese words and their Pinyin pronunciations.

The Google Colab notebook downloads both datasets automatically. They are not uploaded separately to GitHub.

## How the model works

Chinese characters → Embedding (64) → BiLSTM (64) → Dense layer → Pinyin prediction.

I trained the model for 5 epochs with PyTorch.

## Results

| Method | Test accuracy |
|---|---:|
| Most common pronunciation | 92.05% |
| BiLSTM | **97.30%** |

This accuracy is for the one labeled character in each CPP test sentence (10,253 eligible examples), **not** for full sentences. The results from training are saved in `metrics.json`.

Example:

```text
Chinese: 银行行长来了。
Pinyin:  yín háng háng zhǎng lái le。
```

## How to run it

1. Download **[Chinese_Pinyin_Colab.ipynb](Chinese_Pinyin_Colab.ipynb)**.
2. Open [Google Colab](https://colab.research.google.com/) and choose **File → Upload notebook**.
3. Choose a GPU if one is available, then click **Runtime → Run all**.
4. After training, you can enter your own Chinese sentence in the example cell.

If you do **not** want to train it again, set `RUN_TRAINING=False` in the notebook and upload the already-trained `cpp_bilstm.pt` when prompted.

## Files

- `Chinese_Pinyin_Colab.ipynb`: all code, dataset downloading, training, evaluation, and example inputs.
- `cpp_bilstm.pt`: saved trained model.
- `metrics.json`: measured training and test results.
- `README.md`: this explanation.

## References

- Park, K., & Lee, S. (2020). *g2pM: A Neural Grapheme-to-Phoneme Conversion Package for Mandarin Chinese Based on a New Open Benchmark Dataset*. [Paper](https://arxiv.org/abs/2004.03136), [CPP dataset](https://github.com/kakaobrain/g2pm) (Apache 2.0).
- [CC-CEDICT](https://www.mdbg.net/chinese/dictionary?page=cc-cedict), CC-CEDICT contributors / MDBG (CC BY-SA 4.0).
