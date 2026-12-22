from __future__ import annotations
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
            for row in csv.DictReader(stream, delimiter='\t'):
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
