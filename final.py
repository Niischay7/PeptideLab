import numpy as np, pandas as pd
exec(open("eval3.py").read().split("X=np.array")[0])
from scipy.stats import rankdata as r
te=pd.read_csv("test.csv"); T=te.sequence.values
X=np.load("X.npy"); XT=np.array([feats(s) for s in T])
p1=H(max_iter=200,learning_rate=.05,max_depth=4,l2_regularization=5).fit(X,y).predict_proba(XT)[:,1]
p2=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000)).fit(X,y).predict_proba(XT)[:,1]
base=(r(p1)+r(p2))/(2*len(T))
# exact shared 8-mer with train -> same-protein neighbours; use their label mean
k=8; idx={}
for s,l in zip(S,y):
    for i in range(len(s)-k+1): idx.setdefault(s[i:i+k],[]).append(l)
final=base.copy(); n=0
for j,s in enumerate(T):
    ls=[l for i in range(len(s)-k+1) for l in idx.get(s[i:i+k],[])]
    if ls: final[j]=0.25*base[j]+0.75*np.mean(ls); n+=1
print("rows adjusted",n)
pd.DataFrame({"id":te.id,"label":final}).to_csv("submission.csv",index=False)
