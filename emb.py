import torch,numpy as np,pandas as pd,sys
from transformers import AutoTokenizer,AutoModel
name="facebook/esm2_t12_35M_UR50D"
tok=AutoTokenizer.from_pretrained(name);m=AutoModel.from_pretrained(name).eval().to("mps")
def emb(seqs):
    out=[]
    for i in range(0,len(seqs),256):
        b=tok(list(seqs[i:i+256]),return_tensors="pt",padding=True).to("mps")
        with torch.no_grad(): h=m(**b).last_hidden_state[:,1:-1].mean(1)
        out.append(h.cpu().numpy())
    return np.vstack(out)
for f in("train","test"):
    s=pd.read_csv(f+".csv").sequence.values; np.save(f"esm_{f}.npy",emb(s)); print(f,flush=True)
