import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
import scipy.sparse as sp
tr=pd.read_csv("train.csv");S=tr.sequence.values;y=tr.label.values;n=len(y);blk=np.arange(n)//300
AA="ACDEFGHIKLMNPQRSTVWY"
def oh(S,L):
    X=np.zeros((len(S),L*20),np.float32)
    for i,s in enumerate(S):
        for j in range(L):X[i,j*20+AA.index(s[j])]=1
    return X
def cv(mk,X,name):
    o=np.zeros(n)
    for a,b in GroupKFold(5).split(X,y,blk):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
    print(name,round(auc(y,o),4),flush=True);return o
for L in(9,10,17):cv(lambda:LogisticRegression(C=.3,max_iter=3000),oh(S,L),f"LR onehot L{L}")
X9=oh(S,9)
cv(lambda:H(max_iter=400,learning_rate=.05,max_depth=6),X9,"HGB onehot9")
# composition + bag of residues in first 9
comp=np.array([[s[:9].count(a) for a in AA] for s in S],np.float32)
cv(lambda:H(max_iter=300,learning_rate=.05,max_depth=5),np.hstack([X9,comp]),"HGB oh9+comp")
