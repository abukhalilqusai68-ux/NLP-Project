"""CLI: python -m trilingua_phonetic --text '你好，中国！'"""
import argparse
import json
import sys
from .guide import ChinesePhoneticGuide

def main():
    parser = argparse.ArgumentParser(description='Chinese Phonetic Guide (Workflow #5)')
    parser.add_argument('--text', help='Input Chinese text (or stdin)')
    parser.add_argument('--dataset', default='data/cedict_lexicon.tsv.gz')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    text = args.text if args.text is not None else sys.stdin.read().rstrip('\n')
    result = ChinesePhoneticGuide(args.dataset).convert(text)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print('Original:', result.original_text)
        print('Pinyin:  ', result.pinyin_marked)
        print('Numbered:', result.pinyin_numbered)
        if result.unmapped_hanzi:
            print('Unknown Hanzi:', ''.join(result.unmapped_hanzi))

if __name__ == '__main__':
    main()
