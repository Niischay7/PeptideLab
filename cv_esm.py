import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold,GroupKFold
from sklearn.metrics import roc_auc_score
y=pd.read_csv("train.csv").label.values;E=np.load("esm_train.npy");g=np.load("groups.npy")
for nm,sp in(("random",KFold(5,shuffle=True,random_state=0)),("group",GroupKFold(5))):
  for C in(.01,.1):
    o=np.zeros(len(y))
    for a,b in sp.split(E,y,g):
        o[b]=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=2000)).fit(E[a],y[a]).predict_proba(E[b])[:,1]
    print(nm,C,round(roc_auc_score(y,o),4),flush=True)
