import numpy as np,pandas as pd,sys
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
tags=sys.argv[1].split(",")  # e.g. esm,e150,e650 ; "esm" = old 35M file
tr=pd.read_csv("train.csv");te=pd.read_csv("test.csv");y=tr.label.values;n=len(y)
AA="ACDEFGHIKLMNPQRSTVWY"
def oh(S):
    X=np.zeros((len(S),340),np.float32)
    for i,s in enumerate(S):
        for j,c in enumerate(s):X[i,j*20+AA.index(c)]=1
    return X
ld=lambda t,f:np.load(f"esm_{f}.npy" if t=="esm" else f"esm_{t}_{f}.npy")
g=np.arange(n)//300
def base(X,XT,C):
    mk=lambda:make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=2000))
    o=np.zeros(n)
    for a,b in GroupKFold(5).split(X,y,g):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
    return o,mk().fit(X,y).predict_proba(XT)[:,1]
O=oh(tr.sequence.values);OT=oh(te.sequence.values)
res={}
for t in tags:
    E,ET=ld(t,"train"),ld(t,"test")
    for C in(.0003,.001,.003):
        o,p=base(np.hstack([O,E]),np.hstack([OT,ET]),C);a=auc(y,o);print(t,C,round(a,4),flush=True)
        if t not in res or a>res[t][0]:res[t]=(a,o,p)
lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
LO=np.column_stack([lg(res[t][1]) for t in tags]);LT=np.column_stack([lg(res[t][2]) for t in tags])
def nb(P,L):
    Q=np.pad(P,((L,L),(0,0)),mode='edge');return np.hstack([Q[L+o:L+o+len(P)] for o in range(-L,L+1)])
L=16;X=nb(LO,L);XT=nb(LT,L);o=np.zeros(n)
mk=lambda:H(max_iter=150,learning_rate=.05,max_depth=3)
for a,b in GroupKFold(5).split(X,y,g):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
print("base mean",round(auc(y,LO.mean(1)),4),"stack",round(auc(y,o),4))
pd.DataFrame({"id":te.id,"label":mk().fit(X,y).predict_proba(XT)[:,1]}).to_csv("submission_v4.csv",index=False);print("saved")
