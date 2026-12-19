"""Integration smoke tests using the committed CC-CEDICT-derived lexicon."""
from pathlib import Path
import unittest
from trilingua_phonetic import ChinesePhoneticGuide

DATASET = Path(__file__).resolve().parents[1] / "data" / "cedict_lexicon.tsv.gz"

class RealDatasetIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = ChinesePhoneticGuide(DATASET)

    def test_real_vocabulary_size(self):
        self.assertGreater(self.guide.vocabulary_size, 100000)

    def test_simplified_and_traditional(self):
        self.assertEqual(self.guide.convert("中国").pinyin_marked, "zhōng guó")
        self.assertEqual(self.guide.convert("中國").pinyin_marked, "zhōng guó")

    def test_contextual_multi_character_phrases(self):
        self.assertEqual(self.guide.convert("银行行长").pinyin_marked, "yín háng háng zhǎng")
        self.assertEqual(self.guide.convert("音乐").pinyin_marked, "yīn yuè")
        self.assertEqual(self.guide.convert("重庆").pinyin_marked, "chóng qìng")

    def test_punctuation_and_tones(self):
        self.assertEqual(self.guide.convert("你好，中国！").pinyin_marked, "nǐ hǎo，zhōng guó！")

if __name__ == "__main__":
    unittest.main()
