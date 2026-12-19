import tempfile
from pathlib import Path
import unittest
import torch
from neural.train import BiLSTM,load_cpp,metadata,CPPDataset,batch,restrict

class NeuralTests(unittest.TestCase):
    def test_cpp_marker_and_vocab(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/"train.sent").write_text("他走▁了▁。\n他▁重▁来。\n",encoding="utf8")
            (p/"train.lb").write_text("le5\nchong2\n",encoding="utf8")
            rows=load_cpp(p,"train")
            self.assertEqual(rows[0],("他走了。",2,"le5"))
            chars,labels,allowed,majority=metadata(rows)
            self.assertEqual(len(labels),2)
            self.assertIn("重",allowed)
            self.assertIn(majority["了"],labels)
            ds=CPPDataset(rows,chars,labels,24)
            self.assertEqual(len(ds),2)
            x,pos,gold,chs=batch([ds[0],ds[1]])
            self.assertEqual(x.shape[0],2)
            self.assertEqual(len(chs),2)

    def test_neural_forward_backward_and_candidate_mask(self):
        torch.manual_seed(4)
        model=BiLSTM(32,3,8,8)
        x=torch.tensor([[2,3,4],[3,2,0]])
        pos=torch.tensor([1,0])
        logits=model(x,pos)
        self.assertEqual(list(logits.shape),[2,3])
        masked=restrict(logits,["长","重"],{"长":[0,2],"重":[1]})
        self.assertEqual(masked[1].argmax().item(),1)
        loss=torch.nn.functional.cross_entropy(masked,torch.tensor([0,1]))
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_trained_hybrid_avoids_breaking_dictionary_phrases(self):
        from neural.infer import HybridChineseG2P
        root=Path(__file__).resolve().parents[2]
        model=root/"neural/checkpoints/cpp_bilstm.pt"
        lexicon=root/"data/cedict_lexicon.tsv.gz"
        if not model.exists():
            self.skipTest("Trained weights not present")
        hybrid=HybridChineseG2P(model,lexicon)
        bank=hybrid.convert("银行行长来了。")
        self.assertTrue(bank.pinyin_marked.startswith("yín háng háng zhǎng"))
        contextual=hybrid.convert("你们行吗？")
        self.assertTrue(any(t.source=="cc-cedict+cpp-bilstm" for t in contextual.tokens))

if __name__=="__main__":unittest.main()
