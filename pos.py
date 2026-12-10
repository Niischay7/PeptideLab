import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
tr=pd.read_csv("train.csv");S=tr.sequence.values;y=tr.label.values
AA="ACDEFGHIKLMNPQRSTVWY"
X=np.zeros((len(S),17*20),np.float32)
for i,s in enumerate(S):
    for j,c in enumerate(s):X[i,j*20+AA.index(c)]=1
o=np.zeros(len(y))
for a,b in KFold(5,shuffle=True,random_state=0).split(X):
    o[b]=LogisticRegression(C=.1,max_iter=2000).fit(X[a],y[a]).predict_proba(X[b])[:,1]
print("onehot LR",roc_auc_score(y,o))
# per-aa enrichment overall
c=pd.DataFrame({a:[(np.array([a in s for s in S])&(y==l)).sum() for l in(0,1)] for a in AA},index=[0,1]).T
c["ratio"]=c[1]/c[0];print(c.sort_values("ratio").round(2).T.to_string())
print(pd.Series([len(s) for s in S]).value_counts())
print(tr.sample(25,random_state=1).to_string())
