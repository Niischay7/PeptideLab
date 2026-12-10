import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
tr=pd.read_csv("train.csv");S=tr.sequence.values;y=tr.label.values;n=len(y)
AA="ACDEFGHIKLMNPQRSTVWY"
def oh(S):
    X=np.zeros((len(S),340),np.float32)
    for i,s in enumerate(S):
        for j,c in enumerate(s):X[i,j*20+AA.index(c)]=1
    return X
X=np.hstack([oh(S),np.load("esm_train.npy")]);
blk=np.arange(n)//300
oof=np.zeros(n)
for a,b in GroupKFold(5).split(X,y,blk):
    oof[b]=make_pipeline(StandardScaler(),LogisticRegression(C=.003,max_iter=3000)).fit(X[a],y[a]).predict_proba(X[b])[:,1]
print("base blockCV",auc(y,oof));np.save("oof_base.npy",oof)
lg=np.log(oof/(1-oof))
def sm(p,w,self_w=1):
    k=np.ones(2*w+1);k[w]=self_w;return np.convolve(p,k,'same')/np.convolve(np.ones(len(p)),k,'same')
for w in (1,2,3,5,8,12,20):print("smooth",w,round(auc(y,sm(lg,w)),4))
# stacked neighbor features
def nb(p,L=8):
    P=np.pad(p,L,mode='edge');return np.column_stack([P[L+o:L+o+len(p)] for o in range(-L,L+1)])
Z=nb(lg);o2=np.zeros(n)
for a,b in GroupKFold(5).split(Z,y,blk):
    o2[b]=H(max_iter=150,learning_rate=.05,max_depth=3).fit(Z[a],y[a]).predict_proba(Z[b])[:,1]
print("stack",auc(y,o2))
