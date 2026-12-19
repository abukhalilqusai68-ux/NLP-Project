# Verification — Workflow 5 / Mohammad Zuhair AlAli

## Source and preprocessing

The official MDBG CC-CEDICT compressed source was downloaded on 2026-12-19 at 22:30 UTC and preprocessed on the authorized Ubuntu machine.

- CC-CEDICT source: https://www.mdbg.net/chinese/dictionary?page=cc-cedict
- License: CC BY-SA 4.0 (attribution to CC-CEDICT contributors and MDBG)
- Original download SHA-256: `ecba87f22082508c3df08bfb74089b8691127fc8688cdf4ba0149af6870551a0`
- Accepted word-pronunciation rows: **124,772**
- Excluded rows not meeting the strict aligned-Hanzi validation: **825**
- Unique simplified headwords: **120,998**
- Unique traditional headwords: **122,193**
- Unified word keys in lexicon: **197,525**
- Processed file: `data/cedict_lexicon.tsv.gz`

## Real dataset sample checks

| Input | Pinyin with tone marks |
| --- | --- |
| 你好，中国！ | nǐ hǎo，zhōng guó！ |
| 银行行长 | yín háng háng zhǎng |
| 中国 / 中國 | zhōng guó |
| 重庆 | chóng qìng |
| 音乐 | yīn yuè |

The project includes **7 unit tests** with a compact handcrafted fixture and **4 integration test methods** running against the real dataset. Run from `workflow5`:

```bash
python3 -m unittest discover -s tests -v
python3 -m trilingua_phonetic --text '银行行长来了。' --json
```

These are functionality checks, **not a held-out dataset accuracy evaluation**. Disambiguation is lexicon/longest-phrase-based and context-sensitive readings can still be wrong. No neural model was trained.
