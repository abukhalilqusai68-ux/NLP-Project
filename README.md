[readme_bayan_trilingua (1).md](https://github.com/user-attachments/files/36737390/readme_bayan_trilingua.1.md)
# ✨ Bayan (بيان) — TriLingua Multilingual NLP System

**Bayan (بيان)** is an all-in-one, multilingual Natural Language Processing (NLP) web application designed to automatically detect and process **Arabic**, **English**, and **Chinese** text within a single unified interface.

Instead of switching between separate tools for grammar checking, Arabic diacritization, and Chinese Pinyin conversion, Bayan acts as an intelligent end-to-end pipeline that routes input text to the appropriate specialized deep learning engines and highlights all edits visually.

> ⚠️ **Important Note Before Running:** Because the trained model weights exceed GitHub's file size limits, they are hosted externally on Google Drive. Please make sure to complete **Step 4 (Download & Place Model Weights)** below before launching the app.

## 🌟 Key Features

* **🔍 Automatic Hybrid Language Detection:** Combines a Scikit-Learn TF-IDF ML pipeline with a Unicode script verification layer to route Arabic (`ar`), English (`en`), and Chinese (`zh`) text with near-100% accuracy.
* **🇸🇦 Arabic Grammar Correction & Diacritization:**
  * Spelling, grammar, and punctuation repair using **AraBART** with sentence-level chunking.
  * Fast neural vowelization (**التشكيل الآلي**) using **Tashkeel-Nano (ONNX Runtime)**.
* **🇬🇧 English Grammatical Error Correction (GEC):**
  * High-accuracy spelling and grammar correction powered by **Flan-T5-Base** (fine-tuned on CoEdIT + C4_200M) with Beam Search (`k=4`).
* **🇨🇳 Chinese Spelling Correction (CSC) & Pinyin (G2P):**
  * **Multi-task BiLSTM** with dual Detector & Corrector heads and a conservative threshold gate to prevent over-correction.
  * Context-aware **Hybrid BiLSTM + CC-CEDICT** Pinyin converter that disambiguates polyphones (多音字) and neutral tones.
* **🎨 Modern Interactive UI (Streamlit):**
  * Clean, user-friendly interface with one-click processing, quick test samples, copy-ready output, and **color-coded visual diff highlighting** (`old` → `new`).

## 🏗️ System Architecture & Pipeline

```text
User Input (AR / EN / ZH)
          │
          ▼
┌──────────────────────────────┐
│   Hybrid Language Detector   │  (TF-IDF ML Pipeline + Unicode Guard)
└─────────────┬────────────────┘
              │
     ┌────────┴─────────┬──────────────────┐
     ▼                  ▼                  ▼
 [Arabic]           [English]          [Chinese]
     │                  │                  │
     ▼                  ▼                  ▼
 AraBART GEC      Flan-T5-Base       Multi-task BiLSTM
     │              (GEC)                (CSC)
     ▼                                     │
 Tashkeel-Nano                             ▼
  (ONNX)                             Hybrid BiLSTM +
     │                                 CC-CEDICT
     │                                 (Pinyin)
     └────────┬─────────┴──────────────────┘
              ▼
┌──────────────────────────────┐
│  Result + Visual Diff View   │
└──────────────────────────────┘
```

## 📊 Models & Evaluation Summary

| Language | Task | Architecture | Key Optimization | Highlighted Performance |
| :--- | :--- | :--- | :--- | :--- |
| **All (3)** | Language Detection | TF-IDF + ML + Unicode Guard | Hybrid script safety layer | **99.44%** Acc / **99.43%** Macro F1 |
| **Arabic** | Grammar Correction | **AraBART** (Seq2Seq) | Sentence splitting + `no_repeat_ngram_size=3` | **73.92** BLEU / **5.68%** CER / **57.58%** $F_{0.5}$ |
| **Arabic** | Diacritization (تشكيل) | **Tashkeel-Nano** | Exported to **ONNX Runtime** | Fast CPU inference, chained post-GEC |
| **English** | Grammar Correction | **Flan-T5-Base** | Instruction prompting + Beam Search (`k=4`) | **71.04** BLEU / **12.19%** CER |
| **Chinese** | Spelling Correction | **2-Layer Multi-task BiLSTM** | Grid-searched threshold gate (`0.20–0.90`) | **96.95%** Val Accuracy |
| **Chinese** | Phonetics (Pinyin) | **BiLSTM + CC-CEDICT** | 124,784 lexicon entries + neural context | Accurate polyphone & neutral tone handling |

## 📁 Project Structure

```text
TriLingua-App/
├── app.py                        # Streamlit web interface (Bayan UI + Diff Highlighting)
├── engines.py                    # Backend controller for all 6 NLP engines
├── arabic_markings_neural.py     # ONNX wrapper for Arabic diacritization
├── neural/
│   └── infer.py                  # Hybrid Chinese G2P (BiLSTM + CC-CEDICT) inference module
├── weights/                      # Pre-trained / fine-tuned model weights (download separately)
│   ├── language_detector.pkl
│   ├── arabic_gec_model/
│   ├── model.onnx
│   ├── english_gec_flan_t5_base/
│   ├── chinese_csc_multitask_best.pt
│   ├── cpp_bilstm.pt
│   └── cedict_lexicon.tsv.gz
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/bayan-trilingua.git
cd bayan-trilingua
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install streamlit torch transformers onnxruntime joblib scikit-learn numpy
```

*(Or if you have a `requirements.txt` file: `pip install -r requirements.txt`)*

### 4. ⚠️ Download & Place Model Weights (Required)

The application **will not run** without the trained model weights. Follow these steps before launching the app:

1. **Download the model weights folder** from Google Drive:
   * 👉 **[Download Model Weights (Google Drive)](https://drive.google.com/drive/folders/1JRc7fHLP4s6fUKK6LzUKbBPre1q9p3uj?usp=sharing)**
2. **Extract / Place the files** inside a `weights/` folder in the root project directory (`TriLingua-App/`).
3. **Verify the folder structure:** Make sure all model files are placed directly inside a single `weights/` folder (avoid nested folders like `weights/weights/`):
   ```text
   TriLingua-App/
   └── weights/
       ├── language_detector.pkl
       ├── arabic_gec_model/
       ├── model.onnx
       ├── english_gec_flan_t5_base/
       ├── chinese_csc_multitask_best.pt
       ├── cpp_bilstm.pt
       └── cedict_lexicon.tsv.gz
   ```

### 5. Run the Application

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

## 🧪 Example Outputs

### Arabic (Correction + Diacritization)
* **Input:** `انشاء الله سوف نذهب الى الجامعه غدا فى الصباح`
* **Output:** `إِنْ شَاءَ اللَّهُ سَوْفَ نَذْهَبُ إِلَى الْجَامِعَةِ غَدًا فِي الصَّبَاحِ`

### English (Grammatical Error Correction)
* **Input:** `Artificial inteligence have become one of the most importent technologies today.`
* **Output:** `Artificial intelligence has become one of the most important technologies today.`

### Chinese (CSC + Context-Aware Pinyin)
* **Input:** `我门今天去银行办业务，然后去音乐会听音乐。`
* **Corrected:** `我们今天去银行办业务，然后去音乐会听音乐。`
* **Pinyin:** `wǒ men jīn tiān qù yín háng bàn yè wù，rán hòu qù yīn yuè huì tīng yīn yuè。`

## 👥 Team Members

This project was developed collaboratively by a team of 5 students for the **Natural Language Processing** course:

| Team Member | Student ID | Role & Assigned Modules |
| :--- | :---: | :--- |
| **Qusai Riyad Shafiq Abu Khalil** | `2350908018` | Team Leader · Hybrid Language Detector, Chinese CSC (BiLSTM), System Integration & UI |
| **Ziad Fadi Ata Al-Buraisi** | `2300908093` | Arabic GEC (AraBART) |
| **Hamad Azzam Hamad Aknan** | `2300908005` | Arabic Diacritization (Tashkeel-Nano ONNX) |
| **Ahmad Ihmaid Hamad Al-Oleimat** | `2300908064` | English GEC (Flan-T5-Base) |
| **Mohammad Zuhair Mohammad Al-Ali** | `2300908006` | Chinese Pinyin (Hybrid BiLSTM + CC-CEDICT) |

## 📄 License

This project is developed for academic and educational purposes. Feel free to reference or build upon it with proper attribution.
