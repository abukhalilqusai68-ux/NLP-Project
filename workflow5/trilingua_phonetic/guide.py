"""Dataset-driven Mandarin Hanzi-to-Pinyin phonetic guide (Workflow #5)."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import csv
import gzip
from pathlib import Path
import re

_MARKS = {'a':'āáǎà','e':'ēéěè','i':'īíǐì','o':'ōóǒò','u':'ūúǔù','ü':'ǖǘǚǜ'}
_PINYIN = re.compile(r'^([A-Za-züÜvV:]+)([1-5])?$')


def is_hanzi(ch: str) -> bool:
    n = ord(ch)
    return 0x3400 <= n <= 0x9FFF or 0xF900 <= n <= 0xFAFF or 0x20000 <= n <= 0x2FA1F


def tone_mark(syllable: str) -> str:
    """Convert numbered Pinyin (lv4, lu:4, zhong1) into tone marks."""
    m = _PINYIN.fullmatch(syllable.strip())
    if not m:
        return syllable
    value = m[1].lower().replace('u:', 'ü').replace('v', 'ü')
    tone = int(m[2] or '5')
    if tone == 5:
        return value
    if 'a' in value:
        position = value.index('a')
    elif 'e' in value:
        position = value.index('e')
    elif 'ou' in value:
        position = value.index('o')
    else:
        vowels = [i for i, c in enumerate(value) if c in _MARKS]
        if not vowels:
            return value
        position = vowels[-1]
    return value[:position] + _MARKS[value[position]][tone - 1] + value[position + 1:]


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int
    pinyin_marked: str | None
    pinyin_numbered: str | None
    source: str
    alternative_readings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Result:
    original_text: str
    pinyin_marked: str
    pinyin_numbered: str
    tokens: tuple[Token, ...]
    unmapped_hanzi: tuple[str, ...]

    def to_dict(self) -> dict:
        return {'original_text': self.original_text,
                'pinyin_marked': self.pinyin_marked,
                'pinyin_numbered': self.pinyin_numbered,
                'tokens': [{**asdict(t), 'alternative_readings': list(t.alternative_readings)} for t in self.tokens],
                'unmapped_hanzi': list(self.unmapped_hanzi)}


class ChinesePhoneticGuide:
    """Longest dictionary phrase match, with alternate pronunciations retained.

    Uses official CC-CEDICT-derived TSV; no neural model is trained.
    """
    def __init__(self, dataset_path: str | Path = 'data/cedict_lexicon.tsv.gz'):
        dataset_path = Path(dataset_path)
        if not dataset_path.is_file():
            raise FileNotFoundError(f'Dataset not found: {dataset_path}. Run python scripts/download_dataset.py')
        opener = gzip.open if dataset_path.suffix == '.gz' else open
        self.readings: dict[str, list[tuple[str, ...]]] = {}
        self.trie: dict = {}
        with opener(dataset_path, 'rt', encoding='utf-8-sig', newline='') as stream:
            rows = csv.DictReader(stream, delimiter='\t')
            if not rows.fieldnames or not {'simplified','traditional','pinyin_numbers'}.issubset(rows.fieldnames):
                raise ValueError('Invalid CC-CEDICT TSV columns')
            for row in rows:
                syllables = tuple(row['pinyin_numbers'].split())
                for word in {row['simplified'], row['traditional']}:
                    if len(word) != len(syllables) or not all(is_hanzi(ch) for ch in word):
                        continue
                    readings = self.readings.setdefault(word, [])
                    if syllables not in readings:
                        readings.append(syllables)
        for word in self.readings:
            node = self.trie
            for ch in word:
                node = node.setdefault(ch, {})
            node['$'] = word

    @property
    def vocabulary_size(self) -> int:
        return len(self.readings)

    def convert(self, text: str) -> Result:
        if not isinstance(text, str):
            raise TypeError('text must be a string')
        tokens = []
        unmapped = []
        i = 0
        while i < len(text):
            if not is_hanzi(text[i]):
                j = i + 1
                while j < len(text) and not is_hanzi(text[j]):
                    j += 1
                tokens.append(Token(text[i:j], i, j, None, None, 'original'))
                i = j
                continue
            node = self.trie
            match = None
            for ch in text[i:]:
                node = node.get(ch)
                if node is None:
                    break
                if '$' in node:
                    match = node['$']
            if match is None:
                tokens.append(Token(text[i], i, i+1, None, None, 'unmapped'))
                unmapped.append(text[i])
                i += 1
                continue
            reading = self.readings[match][0]
            alternatives = tuple(' '.join(r) for r in self.readings[match][1:])
            marked = ' '.join(tone_mark(s) for s in reading)
            numbered = ' '.join(s.lower().replace('u:', 'v').replace('ü','v') for s in reading)
            tokens.append(Token(match, i, i+len(match), marked, numbered, 'cc-cedict', alternatives))
            i += len(match)
        def render(attr):
            output = []
            previous_phonetic = False
            for token in tokens:
                pronunciation = getattr(token, attr)
                if pronunciation is not None:
                    if previous_phonetic:
                        output.append(' ')
                    output.append(pronunciation)
                    previous_phonetic = True
                else:
                    output.append(token.text)
                    previous_phonetic = False
            return ''.join(output)
        return Result(text, render('pinyin_marked'), render('pinyin_numbered'), tuple(tokens), tuple(dict.fromkeys(unmapped)))
