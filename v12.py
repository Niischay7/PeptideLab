import numpy as np,pandas as pd,sys
from collections import deque
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
tr=pd.read_csv("train.csv");te=pd.read_csv("test.csv");y=tr.label.values;n=len(y);g=np.arange(n)//300
Z=np.load("base_cache.npz");LO,LT=Z["LO"],Z["LT"]
lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
L=16;MAXS=int(sys.argv[1]) if len(sys.argv)>1 else 8
def shift(a,b):
    for k in range(1,MAXS+1):
        if a[k:]==b[:-k]:return k
        if b[k:]==a[:-k]:return -k
    return 0
def graph(S):
    N=len(S);adj=[[] for _ in range(N)]
    for i in range(N):
        for j in range(i+1,min(N,i+L+1)):
            k=shift(S[i],S[j])
            if k:adj[i].append((j,k));adj[j].append((i,-k))
    return adj
def layout(adj):
    N=len(adj);comp=-np.ones(N,int);pos=np.zeros(N)
    c=0
    for s in range(N):
        if comp[s]>=0:continue
        comp[s]=c;q=deque([s])
        while q:
            u=q.popleft()
            for v,k in adj[u]:
                if comp[v]<0:comp[v]=c;pos[v]=pos[u]+k;q.append(v)
        c+=1
    return comp,pos
def feats(P,adj,comp,pos):
    N=len(P);cols=[];df=pd.DataFrame({"c":comp,"p":pos})
    gp=df.groupby("c")["p"];mn=gp.transform("min").values;mx=gp.transform("max").values;sz=gp.transform("size").values
    p0=pos-mn;span=mx-mn
    cols+= [p0,span,mx-pos,sz,np.where(span>0,p0/np.maximum(span,1),.5)]
    idx=pd.Series(range(N)).groupby(comp).apply(list)
    sm={bw:np.zeros((N,P.shape[1])) for bw in(1,2,4,8)}
    for ids in idx:
        ids=np.array(ids);pp=pos[ids];D=pp[:,None]-pp[None,:]
        for bw in sm:
            W=np.exp(-.5*(D/bw)**2);sm[bw][ids]=(W@P[ids])/W.sum(1,keepdims=True)
    # directional (left / right) means
    left=np.zeros((N,P.shape[1]));right=np.zeros((N,P.shape[1]))
    for ids in idx:
        ids=np.array(ids);pp=pos[ids];D=pp[:,None]-pp[None,:]
        for M,out in(((D>0)&(D<=6),left),((D<0)&(D>=-6),right)):
            W=M.astype(float);cnt=W.sum(1,keepdims=True);out[ids]=np.where(cnt>0,(W@P[ids])/np.maximum(cnt,1),P[ids])
    return np.hstack([np.column_stack(cols)]+[sm[b] for b in sm]+[left,right,P])
def nb(P,L2):
    Q=np.pad(P,((L2,L2),(0,0)),mode='edge');return np.hstack([Q[L2+o:L2+o+len(P)] for o in range(-L2,L2+1)])
adj=graph(list(tr.sequence.values));adjT=graph(list(te.sequence.values))
comp,pos=layout(adj);compT,posT=layout(adjT)
print("components",comp.max()+1,compT.max()+1,"max size",np.bincount(comp).max(),flush=True)

Str=list(tr.sequence.values);Ste=list(te.sequence.values)
K=9;kidx={}
for i,s in enumerate(Str):
    for j in range(len(s)-K+1):kidx.setdefault(s[j:j+K],set()).add(i)
def links(S,self_train):
    out=[]
    for i,s in enumerate(S):
        c=set()
        for j in range(len(s)-K+1):c|=kidx.get(s[j:j+K],set())
        c.discard(i) if self_train else None
        r=[]
        for j in c:
            k=shift(s,Str[j]) if True else 0
            if k:r.append((j,abs(k)))
        out.append(r)
    return out
LK=links(Str,True);LKT=links(Ste,False)
print("rows with cross-links: train",sum(1 for r in LK if r),"test",sum(1 for r in LKT if r),flush=True)
wk={1:3.9,2:3.3,3:2.8,4:2.3,5:1.45,6:1.8,7:1.5,8:1.3,9:1.2,10:1.1,11:1.0,12:1.0}
folds=np.zeros(n,int)
for f,(a,b) in enumerate(GroupKFold(5).split(LO,y,g)):folds[b]=f
def lf(LKl,own,comp_):
    N=len(LKl);S_=np.zeros(N);C_=np.zeros(N);M_=np.zeros(N)
    for i,r in enumerate(LKl):
        for j,k in r:
            if own is not None and folds[j]==own[i]:continue
            w=wk.get(k,1);S_[i]+=(2*y[j]-1)*w;C_[i]+=1;M_[i]=max(M_[i],w)
    d=pd.DataFrame({"S":S_,"C":C_}).groupby(comp_).transform("sum").values
    return np.column_stack([S_,C_,M_,d,d[:,0]/np.maximum(d[:,1],1)])
LF=lf(LK,folds,comp);LFT=lf(LKT,None,compT)
mk=lambda:H(max_iter=200,learning_rate=.05,max_depth=3,l2_regularization=1)
def run(X,XT):
    o=np.zeros(n)
    for a,b in GroupKFold(5).split(X,y,g):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
    return o,mk().fit(X,y).predict_proba(XT)[:,1]
X=np.hstack([feats(LO,adj,comp,pos),nb(LO,8),LF]);XT=np.hstack([feats(LT,adjT,compT,posT),nb(LT,8),LFT])
o1,p1=run(X,XT);print("stage1",round(auc(y,o1),4),flush=True)
cur,curT,best=(o1,p1),None,None
for st in(2,3):
    l,lt=lg(cur[0])[:,None],lg(cur[1])[:,None]
    X2=np.hstack([X,feats(l,adj,comp,pos),nb(l,8)]);XT2=np.hstack([XT,feats(lt,adjT,compT,posT),nb(lt,8)])
    cur=run(X2,XT2);print("stage",st,round(auc(y,cur[0]),4),flush=True)
    pd.DataFrame({"id":te.id,"label":cur[1]}).to_csv(f"submission_v12_s{st}.csv",index=False)
m=LF[:,1]>0;print("train rows with usable cross-fold links",m.sum(),"AUC of link score",round(auc(y[m],LF[m,0]),4),"base oof auc there",round(auc(y[m],LO[m,0]),4))
