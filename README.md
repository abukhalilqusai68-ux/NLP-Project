# 🌐 Bayan (بيان) — Tri-Language NLP System

**Bayan** is an integrated Natural Language Processing (NLP) web application that automatically detects and processes **Arabic**, **English**, and **Chinese** text through a unified pipeline of six specialized machine learning and deep learning models, wrapped in an interactive **Streamlit** interface with visual diff highlighting.

---

## ✨ Key Features

- **Automatic Language Detection:** Instantly identifies whether the input text is Arabic, English, or Chinese with confidence scoring.
- **Arabic Processing:**
  - Spelling & Grammatical Error Correction (GEC).
  - Neural Arabic Diacritization (*Tashkeel*) powered by an optimized ONNX model.
- **English Processing:**
  - Grammatical & Spelling Error Correction using a fine-tuned `google/flan-t5-base` model.
- **Chinese Processing:**
  - Chinese Spelling Check (CSC) via a multitask deep learning model.
  - Neural Pinyin Generation powered by a BiLSTM model backed by the CC-CEDICT lexicon.
- **Visual Diff & Modern UI:** Clean Streamlit interface that highlights exact character/word-level corrections side-by-side for easy review.

---

## 🧠 Models & Pipeline Architecture

| Language | Task | Model / Architecture | Weight File |
| :--- | :--- | :--- | :--- |
| **All** | Language Detection | Trained Classifier | `weights/language_detector.pkl` |
| **Arabic** | Grammar & Spelling Correction | Neural Arabic GEC | `weights/arabic_gec_model/` |
| **Arabic** | Diacritization (Tashkeel) | Tashkeel-Nano (ONNX Runtime) | `weights/model.onnx` |
| **English** | Grammar & Spelling Correction | Fine-tuned `google/flan-t5-base` (CoEdIT + C4_200M; 71.04 BLEU, 20.98% WER) | `weights/english_gec_flan_t5_base/` |
| **Chinese** | Spelling Correction (CSC) | Multitask PyTorch Model | `weights/chinese_csc_multitask_best.pt` |
| **Chinese** | Pinyin Generation | BiLSTM + CC-CEDICT Lexicon (124,784 entries) | `weights/cpp_bilstm.pt` & `weights/cedict_lexicon.tsv.gz` |

---

## 📁 Project Structure

```text
.
├── app.py                        # Streamlit web application & Visual Diff UI
├── engines.py                    # Unified NLP inference engines & routing pipeline
├── arabic_markings_neural.py     # Arabic neural diacritization (Tashkeel) module
├── setup_pinyin.py               # Utility script to build/verify the CC-CEDICT lexicon
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
└── weights/
