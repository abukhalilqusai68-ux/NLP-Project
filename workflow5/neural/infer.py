"""Use the trained BiLSTM for ambiguous Hanzi and CC-CEDICT for other text."""
import argparse
import json
from pathlib import Path
import torch
from .train import BiLSTM,restrict
from trilingua_phonetic.guide import ChinesePhoneticGuide,Token,Result,tone_mark

class NeuralPolyphone:
    def __init__(self,checkpoint):
        payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
        self.chars=payload["chars"]
        self.labels=payload["labels"]
        self.allowed=payload["allowed"]
        self.inverse_labels={v:k for k,v in self.labels.items()}
        cfg=payload["config"]
        self.radius=cfg["radius"]
        self.model=BiLSTM(len(self.chars),len(self.labels),cfg["embed"],cfg["hidden"])
        self.model.load_state_dict(payload["state_dict"],strict=True)
        self.model.eval()

    def has_alternatives(self,ch):
        return len(self.allowed.get(ch,()))>1

    def predict_many(self,text,positions):
        if not positions:return {}
        max_context=2*self.radius+1
        tokens=torch.zeros((len(positions),max_context),dtype=torch.long)
        offsets=torch.zeros(len(positions),dtype=torch.long)
        for i,pos in enumerate(positions):
            if pos<0 or pos>=len(text):raise ValueError("Target position outside text")
            first=max(0,pos-self.radius)
            last=min(len(text),pos+self.radius+1)
            seq=[self.chars.get(ch,1) for ch in text[first:last]]
            tokens[i,:len(seq)]=torch.tensor(seq)
            offsets[i]=pos-first
        with torch.inference_mode():
            guesses=restrict(self.model(tokens,offsets),[text[p] for p in positions],self.allowed).argmax(-1).tolist()
        return {p:self.inverse_labels[guess] for p,guess in zip(positions,guesses)}

class HybridChineseG2P:
    def __init__(self,checkpoint,dictionary):
        self.neural=NeuralPolyphone(checkpoint)
        self.lexicon=ChinesePhoneticGuide(dictionary)

    def convert(self,text):
        original=self.lexicon.convert(text)
        # Prefer attested multi-character lexicon readings (e.g. 银行 = yin2 hang2).
        # Use the neural model for standalone Hanzi and dictionary-ambiguous words.
        positions=[token.start+k for token in original.tokens if token.pinyin_numbered is not None
                   and (len(token.text)==1 or token.alternative_readings)
                   for k,ch in enumerate(token.text) if self.neural.has_alternatives(ch)]
        neural_results=self.neural.predict_many(text,positions)
        new_tokens=[]
        for token in original.tokens:
            if token.pinyin_numbered is None:
                new_tokens.append(token);continue
            readings=token.pinyin_numbered.split()
            changed=False
            for i in range(min(len(token.text),len(readings))):
                if token.start+i in neural_results:
                    readings[i]=neural_results[token.start+i]
                    changed=True
            if changed:
                updated=Token(token.text,token.start,token.end," ".join(tone_mark(x) for x in readings)," ".join(readings),"cc-cedict+cpp-bilstm",token.alternative_readings)
            else:
                updated=token
            new_tokens.append(updated)

        def output(field):
            chunks=[];last_is_pinyin=False
            for token in new_tokens:
                val=getattr(token,field)
                if val is None:
                    chunks.append(token.text)
                    last_is_pinyin=False
                else:
                    if last_is_pinyin: chunks.append(" ")
                    chunks.append(val)
                    last_is_pinyin=True
            return "".join(chunks)
        return Result(text,output("pinyin_marked"),output("pinyin_numbered"),tuple(new_tokens),original.unmapped_hanzi)

def main():
    folder=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description="Hybrid Mandarin Pinyin with a trained BiLSTM")
    p.add_argument("--text",required=True)
    p.add_argument("--checkpoint",default=str(folder/"checkpoints"/"cpp_bilstm.pt"))
    p.add_argument("--dictionary",default=str(folder.parent/"data"/"cedict_lexicon.tsv.gz"))
    p.add_argument("--json",action="store_true")
    args=p.parse_args()
    result=HybridChineseG2P(args.checkpoint,args.dictionary).convert(args.text)
    if args.json: print(json.dumps(result.to_dict(),ensure_ascii=False,indent=2))
    else:print("Input:",result.original_text,"\nPinyin:",result.pinyin_marked,"\nNumbered:",result.pinyin_numbered)

if __name__=="__main__":main()
