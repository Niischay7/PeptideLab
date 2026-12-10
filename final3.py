import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier as H
from scipy.stats import rankdata
tr=pd.read_csv("train.csv");te=pd.read_csv("test.csv");S=tr.sequence.values;T=te.sequence.values;y=tr.label.values
AA="ACDEFGHIKLMNPQRSTVWY"
def oh(S):
    X=np.zeros((len(S),340),np.float32)
    for i,s in enumerate(S):
        for j,c in enumerate(s):X[i,j*20+AA.index(c)]=1
    return X
X=np.hstack([oh(S),np.load("esm_train.npy")]);XT=np.hstack([oh(T),np.load("esm_test.npy")])
m=make_pipeline(StandardScaler(),LogisticRegression(C=.003,max_iter=3000)).fit(X,y)
pt=np.clip(m.predict_proba(XT)[:,1],1e-4,1-1e-4);lt=np.log(pt/(1-pt))
oof=np.load("oof_base.npy");lo=np.log(oof/(1-oof))
for nm,v in(("train oof",lo),("test",lt)):print(nm,"lag1 corr",round(np.corrcoef(v[1:],v[:-1])[0,1],3),"lag2",round(np.corrcoef(v[2:],v[:-2])[0,1],3),"std",round(v.std(),3))
def nb(p,L=8):
    P=np.pad(p,L,mode='edge');return np.column_stack([P[L+o:L+o+len(p)] for o in range(-L,L+1)])
st=H(max_iter=150,learning_rate=.05,max_depth=3).fit(nb(lo),y)
ps=st.predict_proba(nb(lt))[:,1]
final=.5*rankdata(ps)/len(ps)+.5*rankdata(lt)/len(lt)
pd.DataFrame({"id":te.id,"label":final}).to_csv("submission_v3.csv",index=False);print("ok",np.corrcoef(rankdata(ps),rankdata(lt))[0,1])
