"""Train real context-aware Chinese polyphone classifier using official CPP splits.
Run from workflow5: python3 -m neural.train --data-dir neural/data
"""
import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

class BiLSTM(nn.Module):
    def __init__(self,vocab_count,class_count,embed=64,hidden=64,dropout=0.2):
        super().__init__()
        self.emb=nn.Embedding(vocab_count,embed,padding_idx=0)
        self.lstm=nn.LSTM(embed,hidden,bidirectional=True,batch_first=True)
        self.head=nn.Sequential(nn.Linear(2*hidden,hidden),nn.Tanh(),nn.Dropout(dropout),nn.Linear(hidden,class_count))
    def forward(self,x,positions):
        contexts,_=self.lstm(self.emb(x))
        return self.head(contexts[torch.arange(x.size(0),device=x.device),positions])

def load_cpp(folder,split):
    folder=Path(folder)
    sentences=(folder/(split+".sent")).read_text(encoding="utf8").splitlines()
    labels=(folder/(split+".lb")).read_text(encoding="utf8").splitlines()
    if len(sentences)!=len(labels): raise ValueError("Sentences/labels counts differ")
    out=[]
    for s,label in zip(sentences,labels):
        if s.count("▁")!=2: raise ValueError("Bad target markers")
        i=s.index("▁");j=s.index("▁",i+1)
        if j!=i+2: raise ValueError("Target must be single Hanzi")
        out.append((s[:i]+s[i+1:j]+s[j+1:],i,label.strip().lower().replace("u:","v").replace("ü","v")))
    return out

def metadata(rows):
    freq=Counter(ch for text,_,_ in rows for ch in text)
    chars={"<pad>":0,"<unk>":1}
    for c,n in sorted(freq.items(),key=lambda x:(-x[1],x[0])):
        if n>=2 and c not in chars: chars[c]=len(chars)
    labels={lab:i for i,lab in enumerate(sorted(set(label for _,_,label in rows)))}
    counts=defaultdict(Counter)
    for text,pos,label in rows: counts[text[pos]][label]+=1
    allowed={char:[labels[lab] for lab in counter] for char,counter in counts.items()}
    majority={char:max(counter.items(),key=lambda x:(x[1],x[0]))[0] for char,counter in counts.items()}
    return chars,labels,allowed,majority

class CPPDataset(Dataset):
    def __init__(self,rows,chars,labels,radius):
        self.rows=[r for r in rows if r[2] in labels]
        self.chars,self.labels,self.radius=chars,labels,radius
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        text,pos,label=self.rows[i]
        start=max(0,pos-self.radius)
        end=min(len(text),pos+self.radius+1)
        return [self.chars.get(c,1) for c in text[start:end]],pos-start,self.labels[label],text[pos]

def batch(items):
    x=torch.zeros((len(items),max(len(row[0]) for row in items)),dtype=torch.long)
    positions=torch.zeros(len(items),dtype=torch.long);labels=torch.zeros(len(items),dtype=torch.long)
    chars=[]
    for i,(ids,pos,label,ch) in enumerate(items):
        x[i,:len(ids)]=torch.tensor(ids)
        positions[i]=pos;labels[i]=label;chars.append(ch)
    return x,positions,labels,chars

def restrict(logits,chars,allowed):
    valid=torch.zeros_like(logits,dtype=torch.bool)
    for i,ch in enumerate(chars):
        options=allowed.get(ch)
        if options:valid[i,options]=True
        else:valid[i,:]=True
    return logits.masked_fill(~valid,-1e4)

def evaluate(model,data,allowed,majority,labels,batch_size):
    loader=DataLoader(data,batch_size=batch_size,collate_fn=batch)
    model.eval();right=baseline=total=0
    device=next(model.parameters()).device
    with torch.inference_mode():
        for x,positions,gold,chars in loader:
            x=x.to(device);positions=positions.to(device)
            predictions=restrict(model(x,positions),chars,allowed).argmax(-1).tolist()
            truths=gold.tolist()
            right+=sum(a==b for a,b in zip(predictions,truths))
            baseline+=sum(labels.get(majority.get(ch,""),-1)==b for ch,b in zip(chars,truths))
            total+=len(chars)
    return {"samples":total,"accuracy":round(right/total,5),"majority_baseline_accuracy":round(baseline/total,5)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",default="neural/data")
    p.add_argument("--save",default="neural/checkpoints/cpp_bilstm.pt")
    p.add_argument("--metrics",default="neural/metrics.json")
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--radius",type=int,default=24)
    p.add_argument("--embed",type=int,default=64)
    p.add_argument("--hidden",type=int,default=64)
    p.add_argument("--lr",type=float,default=0.003)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto",
                   help="auto selects CUDA if available, otherwise CPU")
    args=p.parse_args()
    random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(args.threads)
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available")
    device=torch.device("cuda" if (args.device=="cuda" or (args.device=="auto" and torch.cuda.is_available())) else "cpu")
    print("Training device:",device,flush=True)
    rows={key:load_cpp(args.data_dir,key) for key in ("train","dev","test")}
    chars,labels,allowed,majority=metadata(rows["train"])
    sets={key:CPPDataset(value,chars,labels,args.radius) for key,value in rows.items()}
    print("Data sizes:",{k:len(v) for k,v in sets.items()},"chars",len(chars),"labels",len(labels),flush=True)
    train=DataLoader(sets["train"],batch_size=args.batch_size,shuffle=True,collate_fn=batch)
    model=BiLSTM(len(chars),len(labels),args.embed,args.hidden).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    best=-1;best_weights=None;history=[];start=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train();total_loss=0;samples=0
        for x,positions,gold,targets in train:
            x=x.to(device);positions=positions.to(device);gold=gold.to(device)
            opt.zero_grad(set_to_none=True)
            prediction=restrict(model(x,positions),targets,allowed)
            loss=nn.functional.cross_entropy(prediction,gold)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            total_loss+=loss.detach().item()*len(targets);samples+=len(targets)
        dev=evaluate(model,sets["dev"],allowed,majority,labels,args.batch_size)
        summary={"epoch":epoch,"loss":round(total_loss/samples,5),"dev_accuracy":dev["accuracy"]}
        print("EPOCH",json.dumps(summary),flush=True);history.append(summary)
        if dev["accuracy"]>best:
            best=dev["accuracy"]
            best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_weights)
    test=evaluate(model,sets["test"],allowed,majority,labels,args.batch_size)
    output=Path(args.save);output.parent.mkdir(exist_ok=True,parents=True)
    torch.save({"state_dict":best_weights,"chars":chars,"labels":labels,"allowed":allowed,"majority":majority,"config":{"radius":args.radius,"embed":args.embed,"hidden":args.hidden}},output)
    result={"device":str(device),"source":"https://github.com/kakaobrain/g2pm","dataset":"CPP","split_sizes":{k:len(v) for k,v in sets.items()},"parameter_count":sum(p.numel() for p in model.parameters()),"training_epochs":args.epochs,"seed":args.seed,"history":history,"dev_accuracy":best,"test":test,"seconds":round(time.perf_counter()-start,2)}
    result["original_split_sizes"]={k:len(v) for k,v in rows.items()}
    result["excluded_unseen_labels"]={k:len(rows[k])-len(sets[k]) for k in sets}
    result["accuracy_definition"]="Correct pronunciation predictions for eligible, pre-marked CPP test target Hanzi only (not complete sentences)"
    Path(args.metrics).write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print("FINAL",json.dumps(result,ensure_ascii=False),flush=True)

if __name__=="__main__":main()
