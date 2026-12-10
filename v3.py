import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata as r
exec(open("eval3.py").read().split("X=np.array")[0])
te=pd.read_csv("test.csv");XT=np.array([feats(s) for s in te.sequence.values])
X=np.load("X.npy");E=np.load("esm_train.npy");ET=np.load("esm_test.npy")
mk={"esm":(lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=2000)),np.hstack([E,X]),np.hstack([ET,XT])),
    "hgb":(lambda:H(max_iter=200,learning_rate=.05,max_depth=4,l2_regularization=5),X,XT),
    "lrf":(lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000)),X,XT)}
oof={};tp={}
for k,(f,A,B) in mk.items():
    o=np.zeros(len(y))
    for a,b in GroupKFold(5).split(A,y,g): o[b]=f().fit(A[a],y[a]).predict_proba(A[b])[:,1]
    oof[k]=r(o);tp[k]=r(f().fit(A,y).predict_proba(B)[:,1])
w={"esm":2,"hgb":1,"lrf":1}
print("blend group-CV",roc_auc_score(y,sum(w[k]*oof[k] for k in w)))
pd.DataFrame({"id":te.id,"label":sum(w[k]*tp[k] for k in w)/(4*len(te))}).to_csv("submission_v3.csv",index=False)
