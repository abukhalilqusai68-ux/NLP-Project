# TriLingua-Processor — Workflow 5: Chinese Phonetic Guide

**Student:** Mohammad Zuhair AlAli (محمد زهير العلي)
**Assigned stage:** Step 5 — Chinese Phonetic Guide (Hanzi → Mandarin Pinyin)

## Dataset: CC-CEDICT

This project uses the actual **CC-CEDICT** Chinese-English dictionary, published by MDBG and the CC-CEDICT contributors. The data contains Simplified Hanzi, Traditional Hanzi, Pinyin with numbered tones, and glosses. This module uses the pronunciation fields.

- **Official source:** https://www.mdbg.net/chinese/dictionary?page=cc-cedict
- **License:** CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)
- **Processing:** download, validate, extract correctly aligned Chinese word/Pinyin pairs, save compressed TSV, log SHA-256 and counts.
- **Outputs:** `data/cedict_lexicon.tsv.gz`, `data/dataset_metadata.json`.

The derived pronunciation lexicon is redistributed under **CC BY-SA 4.0** with attribution to the source and its contributors. The script always downloads an original release (not an invented dataset).

## Run (Python 3.10+, no third-party dependencies)

From this repository root:

```bash
python3 scripts/download_dataset.py
python3 -m trilingua_phonetic --text '你好，中国！'
python3 -m trilingua_phonetic --text '银行行长来了。' --json
python3 -m unittest discover -s tests -v
```

Example response:

```text
Original: 你好，中国！
Pinyin:   nǐ hǎo，zhōng guó！
Numbered: ni3 hao3，zhong1 guo2！
```

For backend integration, **call the module on Chinese text AFTER spelling correction**:

```python
from trilingua_phonetic import ChinesePhoneticGuide

guide = ChinesePhoneticGuide('data/cedict_lexicon.tsv.gz')
corrected_chinese_text = '你好，中国！'  # Output of the team's spelling corrector
result = guide.convert(corrected_chinese_text)
api_output = {'corrected_text': corrected_chinese_text,
              'chinese_phonetic_guide': result.to_dict()}
```

The returned JSON contains the source text, tone-marked and numbered Pinyin, per-token character offsets (for highlighting in UI), alternative readings when present, and unknown characters.

## How it works

1. Parse and validate CC-CEDICT pronunciation records.
2. Build a word-level trie for Simplified and Traditional characters.
3. Greedily select the longest matching dictionary phrase. This improves treatment of polyphonic Hanzi, e.g. `行` in `银行`.
4. Convert numbered Pinyin to tone marks (e.g. `hao3` → `hǎo`) and preserve punctuation and non-Chinese content.
5. Flag unknown characters. The lexicon may contain alternate readings; the first is used as a baseline.

**Honest limitation:** This is a **dataset-driven, dictionary-based NLP baseline**, not a newly trained deep-learning model. It cannot always resolve context-dependent pronunciation within the *same phrase*. A future neural G2P or polyphonic disambiguation model would improve this. Tests of algorithms on a small hand-crafted lexicon are not equivalent to a research benchmark on real labeled sentences.

## Files

- `scripts/download_dataset.py` — obtain and preprocess authentic data.
- `trilingua_phonetic/guide.py` — reusable phonetic guide.
- `trilingua_phonetic/__main__.py` — CLI and JSON output.
- `tests/test_guide.py` — software unit tests.
- `data/` — download location and licensing details.
- `CONTRIBUTION_REPORT.md` — individual contribution summary.

## Attribution

CC-CEDICT contributors / MDBG. *CC-CEDICT Chinese-English Dictionary*, CC BY-SA 4.0. https://www.mdbg.net/chinese/dictionary?page=cc-cedict.

## Current dataset acquisition status (2026-12-19 22:30 UTC)

The **actual** official CC-CEDICT source was downloaded and preprocessed successfully on the user's connected Ubuntu desktop. Its processed data are stored at:

```text
~/Desktop/TriLingua-Workflow5/data/cedict_lexicon.tsv.gz
~/Desktop/TriLingua-Workflow5/data/dataset_metadata.json
```

The source-code ZIP contains dataset metadata but **does not bundle** the large pronunciation lexicon; to run it in any other directory/computer, execute `python3 scripts/download_dataset.py` (Internet access required) or copy the derived data files from that location. See `TEST_RESULTS.md` for the actual row counts and dataset spot checks.

## Deep Learning extension (new)

The trainable NLP implementation is in [`neural/`](neural/README.md): a PyTorch **character embeddings + BiLSTM + classification head** trained from scratch on the official CPP sentence dataset, with a separate train/dev/test evaluation and an optional neural-plus-dictionary inference interface. The lexicon-only `trilingua_phonetic` API above is kept as a baseline for comparison. See [`neural/metrics.json`](neural/metrics.json) for measured accuracy after training.

## Google Colab — no local GPU required

**Recommended for laptops with limited memory:** [Colab_Workflow5_DeepLearning.ipynb](neural/Colab_Workflow5_DeepLearning.ipynb) is a standalone 25-cell Google Colab notebook. It embeds the source code and downloads the **public** CPP and CC-CEDICT datasets, so you do **not** need to clone this **private** GitHub repository from Colab or paste a GitHub access token.

1. While signed into GitHub, open \`workflow5/neural/Colab_Workflow5_DeepLearning.ipynb\` on this branch and **download** the notebook file.
2. Visit https://colab.research.google.com, select **File → Upload notebook**, and upload the downloaded \`.ipynb\`.
3. Choose **Runtime → Change runtime type → GPU** if a GPU is available (CPU fallback is supported).
4. Click **Runtime → Run all** to download datasets, train the model, inspect test accuracy, and try Chinese Pinyin text.
5. In the last notebook cell, set \`DOWNLOAD_RESULTS=True\` to save the newly trained checkpoint, metrics, and provenance to your device.

The notebook can execute entirely in Colab but requires internet access for **public** dataset downloads. Google Colab GPU availability varies; running it does not automatically merge or push anything to GitHub.
