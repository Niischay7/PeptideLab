import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
tr=pd.read_csv("train.csv");S=tr.sequence.values;y=tr.label.values
for k in (4,5,6):
    M=CountVectorizer(analyzer="char",ngram_range=(k,k),binary=True,lowercase=False).fit_transform(S).astype(np.float32).tocsr()
    oof=np.zeros(len(y))
    for a,b in KFold(5,shuffle=True,random_state=0).split(S):
        Sim=(M[b]@M[a].T).toarray()
        idx=np.argsort(-Sim,1)[:,:5]; w=np.take_along_axis(Sim,idx,1)**2+1e-3
        oof[b]=(w*y[a][idx]).sum(1)/w.sum(1)
    print(k,"random-CV kNN AUC",roc_auc_score(y,oof))
