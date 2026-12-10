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
lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
L=16
def nb(P,L):
    Q=np.pad(P,((L,L),(0,0)),mode='edge');return np.hstack([Q[L+o:L+o+len(P)] for o in range(-L,L+1)])
def shift(a,b):
    for k in range(1,9):
        if a[k:]==b[:-k]:return k
        if b[k:]==a[:-k]:return -k
    return 0
def ovf(S,L):
    Sp=list(S);N=len(Sp);F=np.zeros((N,2*L+1),np.float32)
    for i in range(N):
        for o in range(-L,L+1):
            j=i+o
            F[i,o+L]=0 if o==0 or j<0 or j>=N else shift(Sp[i],Sp[j])
    return F

# overlap-masked smoothing: mean logit of overlapping neighbours within +-L
def msm(P,F):
    M=(F!=0).astype(np.float32);Q=np.pad(P,((L,L),(0,0)),mode='edge');out=np.zeros_like(P);cnt=M.sum(1)
    for k in range(P.shape[1]):
        W=np.column_stack([Q[L+o:L+o+len(P),k] for o in range(-L,L+1)]);out[:,k]=((W*M).sum(1)+P[:,k])/(cnt+1)
    return np.column_stack([out,cnt])
def comp(F):
    N=len(F);p=list(range(N))
    def f(x):
        while p[x]!=x:p[x]=p[p[x]];x=p[x]
        return x
    for i in range(N):
        for o in range(-L,L+1):
            if F[i,o+L]!=0 and 0<=i+o<N:p[f(i)]=f(i+o)
    return np.array([f(i) for i in range(N)])
def cf(P,F):
    c=comp(F);d=pd.DataFrame(P).groupby(c);m=d.transform("mean").values;sz=d[0].transform("size").values[:,None]
    mx=d.transform("max").values;mn=d.transform("min").values
    return np.hstack([m,mx,mn,sz]),c
OV=ovf(tr.sequence.values,L);OVT=ovf(te.sequence.values,L)
_,_c=cf(np.zeros((n,1)),OV) if False else (None,None)
cT=comp(OV);cTT=comp(OVT)
def cmean(E,c):return pd.DataFrame(E).groupby(c).transform('mean').values.astype(np.float32)
def base(X,XT,C):
    mk=lambda:make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=2000))
    o=np.zeros(n)
    for a,b in GroupKFold(5).split(X,y,g):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
    return o,mk().fit(X,y).predict_proba(XT)[:,1]
O=oh(tr.sequence.values);OT=oh(te.sequence.values)
res={}
for t in tags:
    E,ET=ld(t,"train"),ld(t,"test");E=np.hstack([E,cmean(E,cT)]);ET=np.hstack([ET,cmean(ET,cTT)])
    for C in(.0003,.001):
        o,p=base(np.hstack([O,E]),np.hstack([OT,ET]),C);a=auc(y,o);print(t,C,round(a,4),flush=True)
        if t not in res or a>res[t][0]:res[t]=(a,o,p)
LO=np.column_stack([lg(res[t][1]) for t in tags]);LT=np.column_stack([lg(res[t][2]) for t in tags])
def nb(P,L):
    Q=np.pad(P,((L,L),(0,0)),mode='edge');return np.hstack([Q[L+o:L+o+len(P)] for o in range(-L,L+1)])
CF,gc=cf(LO,OV);CFT,gct=cf(LT,OVT);print("components",len(set(gc)),len(set(gct)),"max size",np.bincount(gc).max())
X=np.hstack([nb(LO,L),OV!=0,msm(LO,OV),CF]);XT=np.hstack([nb(LT,L),OVT!=0,msm(LT,OVT),CFT]);o=np.zeros(n)
mk=lambda:H(max_iter=150,learning_rate=.05,max_depth=3)
def run(X,XT):
    o=np.zeros(n)
    for a,b in GroupKFold(5).split(X,y,g):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
    return o,mk().fit(X,y).predict_proba(XT)[:,1]
o1,p1=run(X,XT);print("stage1",round(auc(y,o1),4),flush=True)
l1,l1t=lg(o1)[:,None],lg(p1)[:,None]
X2=np.hstack([X,nb(l1,L),msm(l1,OV),cf(l1,OV)[0]]);XT2=np.hstack([XT,nb(l1t,L),msm(l1t,OVT),cf(l1t,OVT)[0]])
o2,p2=run(X2,XT2);print("stage2",round(auc(y,o2),4))
pd.DataFrame({"id":te.id,"label":p2}).to_csv("submission_v9.csv",index=False);print("saved")
