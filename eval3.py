import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
tr=pd.read_csv("train.csv"); S=tr.sequence.values; y=tr.label.values; g=np.load("groups.npy")
AA="ACDEFGHIKLMNPQRSTVWY"; ix={a:i for i,a in enumerate(AA)}
kd=dict(zip(AA,[1.8,2.5,-3.5,-3.5,2.8,-.4,-3.2,4.5,-3.9,3.8,1.9,-3.5,-1.6,-3.5,-4.5,-.8,-.7,4.2,-.9,-1.3]))
chg={'K':1,'R':1,'D':-1,'E':-1,'H':.1}
groups=["AVLIMC","FWY","STNQ","KRH","DE","GP"]
gi={a:i for i,G in enumerate(groups) for a in G}
def feats(s):
    c=np.zeros(20); 
    for a in s: c[ix[a]]+=1
    c/=len(s)
    d=np.zeros(36)
    for a,b in zip(s,s[1:]): d[gi[a]*6+gi[b]]+=1
    h=np.array([kd[a] for a in s]); q=np.array([chg.get(a,0) for a in s])
    ph=[h.mean(),h.std(),h[:6].mean(),h[6:11].mean(),h[11:].mean(),q.sum(),np.abs(q).sum(),len(set(s)),
        max(s.count(a) for a in set(s)), sum(s[i]==s[i+1] for i in range(16))]
    return np.r_[c,d/16,ph]
X=np.array([feats(s) for s in S]); np.save("X.npy",X)
def cv(mk,name,X=X):
    oof=np.zeros(len(y))
    for a,b in GroupKFold(5).split(X,y,g):
        m=mk().fit(X[a],y[a]); oof[b]=m.predict_proba(X[b])[:,1]
    print(name,round(roc_auc_score(y,oof),4)); return oof
o1=cv(lambda:H(max_iter=200,learning_rate=.05,max_depth=4,l2_regularization=5),"HGB")
o2=cv(lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000)),"LR feats")
from scipy.stats import rankdata as r
print("blend",roc_auc_score(y,r(o1)+r(o2)))
