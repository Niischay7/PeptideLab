import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
exec(open("eval3.py").read().split("X=np.array")[0])
te=pd.read_csv("test.csv");XT=np.array([feats(s) for s in te.sequence.values]);X=np.load("X.npy");n=len(y);g2=np.arange(n)//300
lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
Z=np.load("base_cache.npz");LO,LT=[Z["LO"]],[Z["LT"]]
for nm,mk in(("hgb",lambda:H(max_iter=200,learning_rate=.05,max_depth=4,l2_regularization=5)),("lrf",lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000)))):
    o=np.zeros(n)
    for a,b in GroupKFold(5).split(X,y,g2):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
    print(nm,round(auc(y,o),4),flush=True);LO.append(lg(o)[:,None]);LT.append(lg(mk().fit(X,y).predict_proba(XT)[:,1])[:,None])
np.savez("base_cache2.npz",LO=np.hstack(LO),LT=np.hstack(LT));print("cached2")
