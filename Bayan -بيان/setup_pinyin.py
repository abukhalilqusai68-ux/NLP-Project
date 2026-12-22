import csv
import gzip
import re
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
(ROOT / "neural").mkdir(exist_ok=True)
(ROOT / "trilingua_phonetic").mkdir(exist_ok=True)
(ROOT / "weights").mkdir(exist_ok=True)

# 1) neural/__init__.py
(ROOT / "neural" / "__init__.py").write_text("", encoding="utf-8")

# 2) neural/train.py (فقط المعمارية ودالة restrict المطلوبة للتشغيل)
(ROOT / "neural" / "train.py").write_text('''import torch
from torch import nn

class BiLSTM(nn.Module):
    def __init__(self, vocab_count, class_count, embed=64, hidden=64, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_count, embed, padding_idx=0)
        self.lstm = nn.LSTM(embed, hidden, bidirectional=True, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, class_count)
        )

    def forward(self, x, positions):
        contexts, _ = self.lstm(self.emb(x))
        return self.head(contexts[torch.arange(x.size(0), device=x.device), positions])

def restrict(logits, chars, allowed):
    valid = torch.zeros_like(logits, dtype=torch.bool)
    for i, ch in enumerate(chars):
        options = allowed.get(ch)
        if options:
            valid[i, options] = True
        else:
            valid[i, :] = True
    return logits.masked_fill(~valid, -1e4)
''', encoding="utf-8")

# 3) trilingua_phonetic/__init__.py
(ROOT / "trilingua_phonetic" / "__init__.py").write_text(
    "from .guide import ChinesePhoneticGuide, Result, Token, tone_mark\n", encoding="utf-8"
)

# 4) trilingua_phonetic/guide.py
(ROOT / "trilingua_phonetic" / "guide.py").write_text('''from __future__ import annotations
from dataclasses import asdict, dataclass
import csv, gzip, re
from pathlib import Path

_MARKS = {'a':'āáǎà','e':'ēéěè','i':'īíǐì','o':'ōóǒò','u':'ūúǔù','ü':'ǖǘǚǜ'}
_PINYIN = re.compile(r'^([A-Za-züÜvV:]+)([1-5])?$')

def is_hanzi(ch: str) -> bool:
    n = ord(ch)
    return 0x3400 <= n <= 0x9FFF or 0xF900 <= n <= 0xFAFF or 0x20000 <= n <= 0x2FA1F

def tone_mark(syllable: str) -> str:
    m = _PINYIN.fullmatch(syllable.strip())
    if not m: return syllable
    value = m[1].lower().replace('u:', 'ü').replace('v', 'ü')
    tone = int(m[2] or '5')
    if tone == 5: return value
    if 'a' in value: pos = value.index('a')
    elif 'e' in value: pos = value.index('e')
    elif 'ou' in value: pos = value.index('o')
    else:
        vowels = [i for i, c in enumerate(value) if c in _MARKS]
        if not vowels: return value
        pos = vowels[-1]
    return value[:pos] + _MARKS[value[pos]][tone - 1] + value[pos + 1:]

@dataclass(frozen=True)
class Token:
    text: str; start: int; end: int
    pinyin_marked: str | None; pinyin_numbered: str | None
    source: str; alternative_readings: tuple[str, ...] = ()

@dataclass(frozen=True)
class Result:
    original_text: str; pinyin_marked: str; pinyin_numbered: str
    tokens: tuple[Token, ...]; unmapped_hanzi: tuple[str, ...]

class ChinesePhoneticGuide:
    def __init__(self, dataset_path: str | Path):
        dataset_path = Path(dataset_path)
        opener = gzip.open if dataset_path.suffix == '.gz' else open
        self.readings: dict[str, list[tuple[str, ...]]] = {}
        self.trie: dict = {}
        with opener(dataset_path, 'rt', encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream, delimiter='\\t'):
                syllables = tuple(row['pinyin_numbers'].split())
                for word in {row['simplified'], row['traditional']}:
                    if len(word) != len(syllables) or not all(is_hanzi(ch) for ch in word):
                        continue
                    r = self.readings.setdefault(word, [])
                    if syllables not in r: r.append(syllables)
        for word in self.readings:
            node = self.trie
            for ch in word: node = node.setdefault(ch, {})
            node['$'] = word

    def convert(self, text: str) -> Result:
        tokens, unmapped, i = [], [], 0
        while i < len(text):
            if not is_hanzi(text[i]):
                j = i + 1
                while j < len(text) and not is_hanzi(text[j]): j += 1
                tokens.append(Token(text[i:j], i, j, None, None, 'original'))
                i = j; continue
            node, match = self.trie, None
            for ch in text[i:]:
                node = node.get(ch)
                if node is None: break
                if '$' in node: match = node['$']
            if match is None:
                tokens.append(Token(text[i], i, i+1, None, None, 'unmapped'))
                unmapped.append(text[i]); i += 1; continue
            reading = self.readings[match][0]
            alts = tuple(' '.join(r) for r in self.readings[match][1:])
            marked = ' '.join(tone_mark(s) for s in reading)
            numbered = ' '.join(s.lower().replace('u:', 'v').replace('ü', 'v') for s in reading)
            tokens.append(Token(match, i, i+len(match), marked, numbered, 'cc-cedict', alts))
            i += len(match)
        def render(attr):
            out, prev = [], False
            for t in tokens:
                val = getattr(t, attr)
                if val is not None:
                    if prev: out.append(' ')
                    out.append(val); prev = True
                else:
                    out.append(t.text); prev = False
            return ''.join(out)
        return Result(text, render('pinyin_marked'), render('pinyin_numbered'), tuple(tokens), tuple(dict.fromkeys(unmapped)))
''', encoding="utf-8")

# 5) neural/infer.py
(ROOT / "neural" / "infer.py").write_text('''import torch
from .train import BiLSTM, restrict
from trilingua_phonetic.guide import ChinesePhoneticGuide, Token, Result, tone_mark

class NeuralPolyphone:
    def __init__(self, checkpoint):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.chars, self.labels, self.allowed = payload["chars"], payload["labels"], payload["allowed"]
        self.inverse_labels = {v: k for k, v in self.labels.items()}
        cfg = payload["config"]
        self.radius = cfg["radius"]
        self.model = BiLSTM(len(self.chars), len(self.labels), cfg["embed"], cfg["hidden"])
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()

    def has_alternatives(self, ch):
        return len(self.allowed.get(ch, ())) > 1

    def predict_many(self, text, positions):
        if not positions: return {}
        tokens = torch.zeros((len(positions), 2 * self.radius + 1), dtype=torch.long)
        offsets = torch.zeros(len(positions), dtype=torch.long)
        for i, pos in enumerate(positions):
            first, last = max(0, pos - self.radius), min(len(text), pos + self.radius + 1)
            seq = [self.chars.get(ch, 1) for ch in text[first:last]]
            tokens[i, :len(seq)] = torch.tensor(seq)
            offsets[i] = pos - first
        with torch.inference_mode():
            guesses = restrict(self.model(tokens, offsets), [text[p] for p in positions], self.allowed).argmax(-1).tolist()
        return {p: self.inverse_labels[g] for p, g in zip(positions, guesses)}

class HybridChineseG2P:
    def __init__(self, checkpoint, dictionary):
        self.neural = NeuralPolyphone(checkpoint)
        self.lexicon = ChinesePhoneticGuide(dictionary)

    def convert(self, text):
        original = self.lexicon.convert(text)
        positions = [
            t.start + k for t in original.tokens
            if t.pinyin_numbered is not None and (len(t.text) == 1 or t.alternative_readings)
            for k, ch in enumerate(t.text) if self.neural.has_alternatives(ch)
        ]
        neural_results = self.neural.predict_many(text, positions)
        new_tokens = []
        for t in original.tokens:
            if t.pinyin_numbered is None:
                new_tokens.append(t); continue
            readings = t.pinyin_numbered.split()
            changed = False
            for i in range(min(len(t.text), len(readings))):
                if t.start + i in neural_results:
                    readings[i] = neural_results[t.start + i]; changed = True
            if changed:
                new_tokens.append(Token(t.text, t.start, t.end, " ".join(tone_mark(x) for x in readings), " ".join(readings), "cc-cedict+cpp-bilstm", t.alternative_readings))
            else:
                new_tokens.append(t)
        def output(field):
            chunks, last = [], False
            for t in new_tokens:
                val = getattr(t, field)
                if val is None: chunks.append(t.text); last = False
                else:
                    if last: chunks.append(" ")
                    chunks.append(val); last = True
            return "".join(chunks)
        return Result(text, output("pinyin_marked"), output("pinyin_numbered"), tuple(new_tokens), original.unmapped_hanzi)
''', encoding="utf-8")

# 6) تحميل وتجهيز قاموس CC-CEDICT داخل weights/cedict_lexicon.tsv.gz
URL = "https://www.mdbg.net/chinese/export/cedict/cedict_1_0_ts_utf-8_mdbg.txt.gz"
ENTRY = re.compile(r"^(\S+) (\S+) \[([^\]]+)\] /")

def hanzi(ch):
    n = ord(ch)
    return 0x3400 <= n <= 0x9FFF or 0xF900 <= n <= 0xFAFF or 0x20000 <= n <= 0x2FA1F

print("جاري تحميل قاموس CC-CEDICT...")
with urlopen(Request(URL, headers={"User-Agent": "TriLingua/1.0"}), timeout=90) as resp:
    raw = gzip.decompress(resp.read()).decode("utf-8-sig")

rows = []
for line in raw.splitlines():
    if line.startswith("#"):
        continue
    m = ENTRY.match(line)
    if not m:
        continue
    trad, simp, num = m.groups()
    if len(trad) == len(num.split()) and len(simp) == len(num.split()) and all(hanzi(c) for c in trad + simp):
        rows.append((simp, trad, num))

# Prefer modern Mandarin ting1 for 听, retaining the rare yin3 reading.
rare = ("听", "听", "yin3")
if rare in rows and ("听", "聽", "ting1") in rows:
    rows.remove(rare)
    rows.insert(rows.index(("听", "聽", "ting1")) + 1, rare)

out_path = ROOT / "weights" / "cedict_lexicon.tsv.gz"
with gzip.open(out_path, "wt", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t", lineterminator="\n")
    w.writerow(("simplified", "traditional", "pinyin_numbers"))
    w.writerows(rows)

print(f"تم بنجاح! عدد الكلمات في القاموس: {len(rows):,}")
print(f"تم الحفظ في: {out_path}")