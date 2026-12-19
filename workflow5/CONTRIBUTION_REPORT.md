# Individual Contribution — Workflow 5

**Student:** Mohammad Zuhair AlAli (محمد زهير العلي)
**Module:** Chinese Phonetic Guide, Hanzi-to-Mandarin Pinyin (G2P)
**Project:** TriLingua-Processor / NLP-Project

## Completed

1. Selected and downloaded the genuine CC-CEDICT lexicon from MDBG with CC BY-SA 4.0 attribution.
2. Created a Python data preparation pipeline filtering valid Chinese words and aligned numbered Pinyin.
3. Processed 124,772 valid entries (825 excluded) and committed the derived compressed dataset with metadata.
4. Implemented a word-level trie for simplified and traditional Hanzi with longest-phrase matching and tone-mark conversion.
5. Exposed a reusable Python API and a command-line JSON interface for integration after spelling correction.
6. Added unit tests, real-dataset integration checks, instructions and known limitations.

## Intended team integration

After the existing Chinese spelling corrector returns its output, call `ChinesePhoneticGuide(...).convert(corrected_text)`. Only run this module for detected Chinese. The UI can display the `pinyin_marked`, `pinyin_numbered`, and `tokens` values.

## Caveat

This module is a deterministic dataset-driven baseline. It does **not** involve supervised training or benchmarked sentence-level G2P accuracy; polyphonic disambiguation is approximate and depends on phrase coverage.
