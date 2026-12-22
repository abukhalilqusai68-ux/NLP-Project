import torch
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
