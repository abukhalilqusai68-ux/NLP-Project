from pathlib import Path
import gzip
import tempfile
import unittest
from trilingua_phonetic.guide import ChinesePhoneticGuide, tone_mark, is_hanzi

class ToneTest(unittest.TestCase):
    def test_tone_marks(self):
        actual = [tone_mark(s) for s in ('ni3','hao3','Zhong1','guo2','lv4','lu:4','shang5','gui4','ou3')]
        self.assertEqual(actual, ['nǐ','hǎo','zhōng','guó','lǜ','lǜ','shang','guì','ǒu'])
    def test_hanzi(self):
        self.assertTrue(is_hanzi('你'))
        self.assertTrue(is_hanzi('國'))
        self.assertFalse(is_hanzi('A'))

class GuideTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / 'test.tsv.gz'
        with gzip.open(self.path,'wt',encoding='utf-8') as f:
            f.write('simplified\ttraditional\tpinyin_numbers\n')
            f.write('你\t你\tni3\n好\t好\thao3\n你好\t你好\tni3 hao3\n')
            f.write('中国\t中國\tZhong1 guo2\n')
            f.write('行\t行\txing2\n行\t行\thang2\n')
            f.write('银行\t銀行\tyin2 hang2\n行长\t行長\thang2 zhang3\n')
        self.g = ChinesePhoneticGuide(self.path)
    def tearDown(self):
        self.folder.cleanup()
    def test_guide(self):
        r = self.g.convert('你好，中国！')
        self.assertEqual(r.pinyin_marked,'nǐ hǎo，zhōng guó！')
        self.assertEqual(r.pinyin_numbered,'ni3 hao3，zhong1 guo2！')
        self.assertEqual(r.tokens[0].text,'你好')
        self.assertEqual((r.tokens[0].start,r.tokens[0].end),(0,2))
        self.assertEqual(r.unmapped_hanzi,())
    def test_polyphone_phrase(self):
        self.assertEqual(self.g.convert('银行行长').pinyin_marked,'yín háng háng zhǎng')
        self.assertEqual(self.g.convert('行').tokens[0].alternative_readings,('hang2',))
    def test_traditional(self):
        self.assertEqual(self.g.convert('中國').pinyin_marked,'zhōng guó')
    def test_unknown_and_mixed(self):
        self.assertEqual(self.g.convert('Hi! 你好?').pinyin_marked,'Hi! nǐ hǎo?')
        result = self.g.convert('𪚥')
        self.assertEqual(result.unmapped_hanzi,('𪚥',))
        self.assertEqual(result.tokens[0].source,'unmapped')
    def test_empty_and_error(self):
        self.assertEqual(self.g.convert('').pinyin_marked,'')
        with self.assertRaises(TypeError): self.g.convert(None)
        with self.assertRaises(FileNotFoundError): ChinesePhoneticGuide('/nonexistent/cc.tsv.gz')

if __name__ == '__main__':
    unittest.main()
