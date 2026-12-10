import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
exec(open("eval3.py").read().split("X=np.array")[0])
te=pd.read_csv("test.csv");T=te.sequence.values
X=np.load("X.npy");F=np.load("F.npy");FT=np.load("FT.npy")
XT=np.array([feats(s) for s in T])
A=np.hstack([X,F]);B=np.hstack([XT,FT]);p=0
for sd in range(5):
    p=p+H(max_iter=300,learning_rate=.05,max_depth=5,l2_regularization=5,random_state=sd).fit(A,y).predict_proba(B)[:,1]
pd.DataFrame({"id":te.id,"label":p/5}).to_csv("submission_v2.csv",index=False);print("ok")
