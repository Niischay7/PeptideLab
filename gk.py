import numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
tr=pd.read_csv("train.csv");S=tr.sequence.values;y=tr.label.values;g=np.load("groups.npy")
for k in (2,3,4):
    M=CountVectorizer(analyzer="char",ngram_range=(k,k),lowercase=False).fit_transform(S).astype(np.float32).tocsr()
    n=np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
    oof=np.zeros(len(y))
    for a,b in GroupKFold(5).split(S,y,g):
        Sim=(M[b]@M[a].T).toarray()/(n[b][:,None]*n[a][None,:])
        idx=np.argpartition(-Sim,20,1)[:,:20]; s=np.take_along_axis(Sim,idx,1); w=s**4
        oof[b]=(w*y[a][idx]).sum(1)/w.sum(1)
    print(k,"group-CV kNN AUC",round(roc_auc_score(y,oof),4),flush=True)
