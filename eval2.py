import numpy as np, pandas as pd, itertools
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
tr=pd.read_csv("train.csv"); S=tr.sequence.values; y=tr.label.values
# groups: connected components via shared 6-mers
par=list(range(len(S)))
def f(a):
    while par[a]!=a: par[a]=par[par[a]]; a=par[a]
    return a
seen={}
for i,s in enumerate(S):
    for j in range(len(s)-5):
        k=s[j:j+6]
        if k in seen: par[f(i)]=f(seen[k])
        else: seen[k]=i
g=np.array([f(i) for i in range(len(S))]); print("groups",len(set(g)),"largest",pd.Series(g).value_counts().iloc[0])
np.save("groups.npy",g)
def cv(make, name):
    oof=np.zeros(len(y))
    for a,b in GroupKFold(5).split(S,y,g):
        m,Xa,Xb=make(S[a],S[b]); m.fit(Xa,y[a]); oof[b]=m.predict_proba(Xb)[:,1]
    print(name,round(roc_auc_score(y,oof),4)); return oof
def lr(ng,C,an="char"):
    def mk(A,B):
        v=TfidfVectorizer(analyzer=an,ngram_range=ng,sublinear_tf=True); return LogisticRegression(C=C,max_iter=2000),v.fit_transform(A),v.transform(B)
    return mk
for ng,C in [((1,1),1),((1,2),1),((1,2),10),((1,3),3),((3,5),20)]: cv(lr(ng,C),f"LR{ng} C{C}")
