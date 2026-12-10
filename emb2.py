import torch,numpy as np,pandas as pd,sys
from transformers import AutoTokenizer,AutoModel
name=sys.argv[1];tag=sys.argv[2]
tok=AutoTokenizer.from_pretrained(name);m=AutoModel.from_pretrained(name).eval().to("mps")
def emb(seqs):
    out=[]
    for i in range(0,len(seqs),128):
        b=tok(list(seqs[i:i+128]),return_tensors="pt",padding=True).to("mps")
        with torch.no_grad(): hs=m(**b,output_hidden_states=True).hidden_states
        L=len(hs);f=[hs[k][:,1:-1].mean(1) for k in (L//2,3*L//4,L-1)]
        out.append(torch.cat(f,1).cpu().numpy())
    return np.vstack(out)
for f in("train","test"):
    s=pd.read_csv(f+".csv").sequence.values; np.save(f"esm_{tag}_{f}.npy",emb(s)); print(f,flush=True)
