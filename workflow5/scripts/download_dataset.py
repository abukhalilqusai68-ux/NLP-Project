"""Acquire official CC-CEDICT and make pronunciation dataset, licensed CC BY-SA 4.0."""
import argparse
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.request import urlopen, Request

URL = 'https://www.mdbg.net/chinese/export/cedict/cedict_1_0_ts_utf-8_mdbg.txt.gz'
ENTRY = re.compile(r'^(\S+) (\S+) \[([^\]]+)\] /')

def hanzi(ch):
    n = ord(ch)
    return 0x3400 <= n <= 0x9FFF or 0xF900 <= n <= 0xFAFF or 0x20000 <= n <= 0x2FA1F

def prepare(blob: bytes, output: Path):
    if blob[:2] != b'\x1f\x8b':
        raise ValueError('Invalid gzip input')
    raw = gzip.decompress(blob).decode('utf-8-sig')
    rows, source_metadata, excluded = [], [], 0
    for line in raw.splitlines():
        if line.startswith('#!'):
            source_metadata.append(line)
            continue
        if line.startswith('#'):
            continue
        match = ENTRY.match(line)
        if not match:
            excluded += 1
            continue
        traditional, simplified, numbered = match.groups()
        if (len(traditional) != len(numbered.split()) or
            len(simplified) != len(numbered.split()) or
            not all(hanzi(c) for c in traditional+simplified)):
            excluded += 1
            continue
        rows.append((simplified, traditional, numbered))
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'cedict_lexicon.tsv.gz'
    with gzip.open(path, 'wt', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter='\t', lineterminator='\n')
        writer.writerow(('simplified','traditional','pinyin_numbers'))
        writer.writerows(rows)
    metadata = {
        'source': 'CC-CEDICT by the CC-CEDICT contributors / MDBG',
        'source_url': URL,
        'license': 'CC BY-SA 4.0',
        'license_url': 'https://creativecommons.org/licenses/by-sa/4.0/',
        'date_downloaded_utc': datetime.now(timezone.utc).isoformat(),
        'sha256_original': hashlib.sha256(blob).hexdigest(),
        'sha256_processed': hashlib.sha256(path.read_bytes()).hexdigest(),
        'source_metadata': source_metadata,
        'accepted_entries': len(rows),
        'excluded_entries': excluded,
        'unique_simplified': len({r[0] for r in rows}),
        'unique_traditional': len({r[1] for r in rows}),
    }
    (output / 'dataset_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in metadata.items() if k != 'source_metadata'}, indent=2))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, help='Optional locally downloaded original gzip file')
    parser.add_argument('--output-dir', type=Path, default=Path('data'))
    args = parser.parse_args()
    if args.source:
        blob = args.source.read_bytes()
    else:
        print('Downloading original CC-CEDICT from', URL, flush=True)
        with urlopen(Request(URL, headers={'User-Agent':'TriLingua-course/1.0'}), timeout=90) as response:
            blob = response.read()
    prepare(blob, args.output_dir)

if __name__ == '__main__':
    main()
