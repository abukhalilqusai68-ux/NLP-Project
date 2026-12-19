# Chinese Pinyin Converter — Workflow 5

**Student:** Mohammad Zuhair AlAli
**Course:** Natural Language Processing

My part of the project is converting Chinese text into Pinyin (how Chinese words are pronounced).

Some Chinese characters have more than one pronunciation. I used a **BiLSTM** model to predict the pronunciation from the sentence, and a Chinese dictionary to handle the other words.

## Datasets

- **CPP dataset:** Chinese sentences with the correct pronunciation of a marked character. It has 79,117 training examples, 9,893 validation examples and 10,254 test examples.
- **CC-CEDICT:** Chinese dictionary with Pinyin pronunciation, used when converting complete sentences.

Both datasets are in the `data/` folders. The Colab notebook can also download them by itself.

## Model

1. Convert Chinese characters into numbers.
2. Use an **Embedding layer** (64 dimensions).
3. Pass the sentence context through a **Bidirectional LSTM** (64 hidden units in each direction).
4. Predict the pronunciation using a **Dense layer**.
5. Combine the prediction with the dictionary to get the full sentence in Pinyin.

The model was trained for **5 epochs** using PyTorch and Adam.

## Results

| Result | Accuracy |
| --- | ---: |
| Most common pronunciation (baseline) | 92.05% |
| BiLSTM on test data | **97.30%** |

These numbers are for predicting the **marked character** in the CPP test set (10,253 eligible examples), not for the accuracy of complete sentences. The saved results are in `neural/metrics.json`.

Example:

```text
Chinese: 银行行长来了。
Pinyin:  yín háng háng zhǎng lái le。
```

## Run on Google Colab (recommended)

1. Download [Colab_Workflow5_DeepLearning.ipynb](neural/Colab_Workflow5_DeepLearning.ipynb).
2. Open https://colab.research.google.com and choose **File → Upload notebook**.
3. Select a GPU from **Runtime → Change runtime type** if available. CPU also works.
4. Select **Runtime → Run all**.

The notebook downloads the datasets, trains the model and lets you try Chinese sentences. It doesn't need access to our private GitHub repository.

## Run the saved model with Python

From the `workflow5` folder:

```bash
pip install -r requirements.txt
python3 -m neural.infer --text "你好，中国！"
```

To repeat the training (optional):

```bash
python3 -m neural.train --data-dir neural/data --epochs 5 --device auto
```

To run the tests:

```bash
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s neural/tests -v
```

## Main files

- `neural/Colab_Workflow5_DeepLearning.ipynb`: Colab notebook.
- `neural/train.py`: BiLSTM training and evaluation.
- `neural/infer.py`: convert Chinese text to Pinyin with the trained model.
- `neural/checkpoints/cpp_bilstm.pt`: saved model.
- `neural/metrics.json`: training results.
- `neural/data/`: CPP dataset and source information.
- `data/`: CC-CEDICT pronunciation dictionary.
- `trilingua_phonetic/guide.py`: dictionary Pinyin conversion.

## References

- Park, K. and Lee, S. (2020). *g2pM: A Neural Grapheme-to-Phoneme Conversion Package for Mandarin Chinese Based on a New Open Benchmark Dataset*. Interspeech. https://arxiv.org/abs/2004.03136 — CPP dataset, Apache-2.0.
- CC-CEDICT contributors / MDBG: https://www.mdbg.net/chinese/dictionary?page=cc-cedict — CC BY-SA 4.0.
