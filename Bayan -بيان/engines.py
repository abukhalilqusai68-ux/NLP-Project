import re
from pathlib import Path
import joblib
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from arabic_markings_neural import ArabicMarkingsNeural
from neural.infer import HybridChineseG2P

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 1) كشف اللغة (هجين: المودل + فحص الحروف لمنع أي خطأ)
class LanguageDetector:
    def __init__(self, path=WEIGHTS_DIR / "language_detector.pkl"):
        self.pipeline = joblib.load(path)
        self.names = {"ar": "Arabic", "en": "English", "zh": "Chinese"}

    def predict(self, text: str):
        code = self.pipeline.predict([text])[0]
        conf = float(max(self.pipeline.predict_proba([text])[0]) * 100)

        counts = {
            "ar": sum(1 for c in text if "\u0600" <= c <= "\u06FF"),
            "zh": sum(1 for c in text if "\u4E00" <= c <= "\u9FFF"),
            "en": sum(1 for c in text if ("a" <= c.lower() <= "z")),
        }
        dominant = max(counts, key=counts.get)
        if counts[dominant] > 0 and counts.get(code, 0) == 0:
            code = dominant
            conf = 99.5

        return code, self.names.get(code, code), round(conf, 2)


# 2) التصحيح العربي (AraBART)
class ArabicGEC:
    def __init__(self, model_dir=WEIGHTS_DIR / "arabic_gec_model"):
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir)).to(DEVICE)
        self.model.eval()

    @staticmethod
    def _detokenize(text: str) -> str:
        text = re.sub(r"\s+([.,،؛؟!:)])", r"\1", text)
        text = re.sub(r"(\()\s+", r"\1", text)
        return re.sub(r"\s+", " ", text).strip()

    def correct(self, text: str) -> str:
        sentences = re.split(r'(?<=[.؟!\n])\s+', text.strip())
        corrected = []
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            inputs = self.tokenizer(sent, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    num_beams=4,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            corrected.append(self.tokenizer.decode(out[0], skip_special_tokens=True))
        return self._detokenize(" ".join(corrected))


# 3) التشكيل العربي (Tashkeel-Nano ONNX)
class ArabicDiacritizer:
    def __init__(self, onnx_path=WEIGHTS_DIR / "model.onnx"):
        self.engine = ArabicMarkingsNeural(onnx_path)

    def diacritize(self, text: str) -> str:
        return self.engine.diacritize(text)


# 4) التصحيح الإنجليزي (Flan-T5-Base)
class EnglishGEC:
    def __init__(self, model_dir=WEIGHTS_DIR / "english_gec_flan_t5_base"):
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir)).to(DEVICE)
        self.model.eval()

    def correct(self, text: str) -> str:
        sentences = re.split(r'(?<=[.?!\n])\s+', text.strip())
        corrected = []
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            prompt = f"Fix grammatical and spelling errors: {sent}"
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    num_beams=4,
                    early_stopping=True,
                )
            corrected.append(self.tokenizer.decode(out[0], skip_special_tokens=True).strip())
        return " ".join(corrected)


# 5) التصحيح الصيني (BiLSTM CSC)
class _ChineseCSCNet(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, pad_idx=0, dropout=0.30):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.encoder = nn.LSTM(
            embedding_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.detector = nn.Linear(hidden_dim * 2, 1)
        self.corrector = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, x, lengths):
        emb = self.embedding(x)
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.encoder(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.size(1))
        out = self.dropout(out)
        return self.detector(out).squeeze(-1), self.corrector(out)


class ChineseCSC:
    def __init__(self, ckpt_path=WEIGHTS_DIR / "chinese_csc_multitask_best.pt"):
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        self.char2idx = ckpt["char2idx"]
        self.idx2char = {i: c for c, i in self.char2idx.items()}
        self.pad_id = self.char2idx["<PAD>"]
        self.unk_id = self.char2idx["<UNK>"]
        self.threshold = float(ckpt.get("threshold", 0.5))

        self.model = _ChineseCSCNet(len(self.char2idx), pad_idx=self.pad_id).to(DEVICE)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def correct(self, text: str) -> str:
        if not text.strip():
            return ""
        seq = torch.tensor([self.char2idx.get(c, self.unk_id) for c in text], dtype=torch.long)
        x = pad_sequence([seq], batch_first=True, padding_value=self.pad_id).to(DEVICE)
        lengths = torch.tensor([len(seq)], dtype=torch.long)

        det_logits, cor_logits = self.model(x, lengths)
        probs = torch.sigmoid(det_logits)[0].cpu().numpy()
        cor_ids = cor_logits.argmax(-1)[0].cpu().numpy()

        out = []
        for j, ch in enumerate(text):
            pid = int(cor_ids[j])
            if probs[j] >= self.threshold and pid not in (self.pad_id, self.unk_id) and ch in self.char2idx:
                out.append(self.idx2char[pid])
            else:
                out.append(ch)
        return "".join(out)


# 6) الصيني إلى Pinyin (Hybrid BiLSTM + CC-CEDICT)
class ChinesePinyin:
    def __init__(
        self,
        ckpt_path=WEIGHTS_DIR / "cpp_bilstm.pt",
        lexicon_path=WEIGHTS_DIR / "cedict_lexicon.tsv.gz",
    ):
        self.engine = HybridChineseG2P(str(ckpt_path), str(lexicon_path))

    def to_pinyin(self, text: str):
        res = self.engine.convert(text)
        return res.pinyin_marked, res.pinyin_numbered