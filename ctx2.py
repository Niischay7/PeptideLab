import numpy as np,pandas as pd,torch,sys
from collections import deque
from transformers import AutoTokenizer,AutoModel
name,tag=sys.argv[1],sys.argv[2]
tok=AutoTokenizer.from_pretrained(name);m=AutoModel.from_pretrained(name).eval().to("mps")
L=16
def shift(a,b):
    for k in range(1,9):
        if a[k:]==b[:-k]:return k
        if b[k:]==a[:-k]:return -k
    return 0
def layout(S):
    N=len(S);adj=[[] for _ in range(N)]
    for i in range(N):
        for j in range(i+1,min(N,i+L+1)):
            k=shift(S[i],S[j])
            if k:adj[i].append((j,k));adj[j].append((i,-k))
    comp=-np.ones(N,int);pos=np.zeros(N,int);c=0
    for s in range(N):
        if comp[s]>=0:continue
        comp[s]=c;q=deque([s])
        while q:
            u=q.popleft()
            for v,k in adj[u]:
                if comp[v]<0:comp[v]=c;pos[v]=pos[u]+k;q.append(v)
        c+=1
    return comp,pos
def embed(S):
    comp,pos=layout(S);N=len(S);out=np.zeros((N,4*m.config.hidden_size),np.float32)
    segs=[]
    for c in range(comp.max()+1):
        ids=np.where(comp==c)[0];p0=pos[ids].min();ln=pos[ids].max()-p0+17;ch=[None]*ln
        for i in ids:
            for t,a in enumerate(S[i]):
                if ch[pos[i]-p0+t] is None:ch[pos[i]-p0+t]=a
        segs.append((ids,p0,"".join(a or "A" for a in ch)))
    segs.sort(key=lambda x:len(x[2]))
    for b in range(0,len(segs),64):
        B=segs[b:b+64];t=tok([x[2] for x in B],return_tensors="pt",padding=True).to("mps")
        with torch.no_grad():h=m(**t).last_hidden_state.cpu().numpy()
        for (ids,p0,sq),hh in zip(B,h):
            for i in ids:
                o=pos[i]-p0;w=hh[1+o:1+o+17];out[i]=np.concatenate([w[8],w[6:11].mean(0),w[:8].mean(0),w[9:].mean(0)])
    return out
for f in("train","test"):
    S=list(pd.read_csv(f+".csv").sequence.values);np.save(f"esm_{tag}_{f}.npy",embed(S));print(f,flush=True)
