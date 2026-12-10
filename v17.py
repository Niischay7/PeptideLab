import numpy as np,pandas as pd,sys
from collections import deque
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
tr=pd.read_csv("train.csv");te=pd.read_csv("test.csv");y=tr.label.values;n=len(y);g=np.arange(n)//300
Z=np.load("base_cache_ctx.npz");LO,LT=Z["LO"],Z["LT"]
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


def comp3(s):
    v=np.zeros(20);
    for ch in s:v["ACDEFGHIKLMNPQRSTVWY".index(ch)]+=1
    return v/len(s)
def simf(S,Es,K=8):
    N=len(S);km=[set(s[i:i+3] for i in range(15)) for s in S];C=np.array([comp3(s) for s in S]);C=C-C.mean(0);C/=np.linalg.norm(C,axis=1,keepdims=True)+1e-9
    Ens=[]
    for E in Es:
        E=E-E.mean(0);Ens.append(E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-9))
    mats=[Ens[0],Ens[1],C]
    F=np.zeros((N,2*K,len(mats)+1),np.float32)
    for o in range(1,K+1):
        for sgn,off in((1,0),(-1,K)):
            j=np.clip(np.arange(N)+sgn*o,0,N-1)
            for t,M in enumerate(mats):F[:,off+o-1,t]=(M*M[j]).sum(1)
            F[:,off+o-1,len(mats)]=[len(km[i]&km[jj])/len(km[i]|km[jj]) for i,jj in enumerate(j)]
    return F
def wavg(P,F,K=8):
    out=[];Q=np.pad(P,((K,K),(0,0)),mode='edge')
    for t in range(F.shape[2]):
        w=np.maximum(F[:,:,t],0)**3 if t==3 else 1/(1+np.exp(-6*(F[:,:,t]-.5)))
        W=np.column_stack([Q[K+o:K+o+len(P)] if False else Q[K+o:K+o+len(P),0] for o in list(range(1,K+1))+list(range(-K,0))[::-1]])
        out.append(np.column_stack([(w*W).sum(1)/(w.sum(1)+1e-6),w.sum(1)]))
    return np.hstack(out)
E1,E1T=np.load("esm_train.npy"),np.load("esm_test.npy");E2,E2T=np.load("esm_c35_train.npy"),np.load("esm_c35_test.npy")
SM=simf(list(tr.sequence.values),[E1,E2]);SMT=simf(list(te.sequence.values),[E1T,E2T])
SMf,SMTf=SM.reshape(n,-1),SMT.reshape(len(te),-1)

K2=12
folds=np.zeros(n,int)
for f_,(a_,b_) in enumerate(GroupKFold(5).split(LO,y,g)):folds[b_]=f_
SM12=simf(list(tr.sequence.values),[E1,E2],K2);SM12T=simf(list(te.sequence.values),[E1T,E2T],K2)
def pairX(F,P,OVm,N):
    cols=[];idx=np.arange(N)
    offs=list(range(1,K2+1))+list(range(-1,-K2-1,-1))
    Xp=[];J=[]
    for c,o in enumerate(offs):
        j=np.clip(idx+o,0,N-1);ok=((idx+o>=0)&(idx+o<N)).astype(np.float32)
        ov=np.array([shift(a,b) for a,b in zip(OVm[0],[OVm[0][k] for k in j])]) if False else 0
        Xp.append(np.column_stack([F[:,c,:],np.full(N,abs(o)),np.full(N,np.sign(o)),P[:,0],P[idx*0+j,0],np.abs(P[:,0]-P[j,0]),ok]));J.append(j)
    return np.stack(Xp,1),np.stack(J,1)   # N x 2K x f
PX,PJ=pairX(SM12,LO,None,n);PXT,PJT=pairX(SM12T,LT,None,len(te))
Ytr=(y[:,None]==y[PJ]).astype(int)
pm=lambda:H(max_iter=150,learning_rate=.08,max_depth=4)
A=np.zeros(Ytr.shape);f2=PX.shape[2]
for f in range(5):
    tri=np.where(folds!=f)[0];vai=np.where(folds==f)[0]
    msk=(folds[PJ[tri]]!=f)&(PX[tri,:,-1]>0)
    m=pm().fit(PX[tri][msk],Ytr[tri][msk]);A[vai]=m.predict_proba(PX[vai].reshape(-1,f2))[:,1].reshape(len(vai),-1)
msk=PX[:,:,-1]>0;mfull=pm().fit(PX[msk],Ytr[msk]);AT=mfull.predict_proba(PXT.reshape(-1,f2))[:,1].reshape(len(te),-1)
print("pair agree AUC",round(auc(Ytr[msk],A[msk]),4),flush=True)
def agf(P,Am,J,ok):
    v=P[J,0]*ok if False else P[J,0];w=(2*Am-1)*ok
    return np.column_stack([(w*v).sum(1)/(np.abs(w).sum(1)+1e-3),(Am*ok*v).sum(1)/((Am*ok).sum(1)+1e-3),(Am*ok).sum(1),(Am*ok).max(1),(Am*ok>.8).sum(1)])
OKT=PXT[:,:,-1];OK=PX[:,:,-1]
mk=lambda:H(max_iter=200,learning_rate=.05,max_depth=3,l2_regularization=1)
def run(X,XT):
    o=np.zeros(n)
    for a,b in GroupKFold(5).split(X,y,g):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
    return o,mk().fit(X,y).predict_proba(XT)[:,1]
X=np.hstack([feats(LO,adj,comp,pos),nb(LO,8),SMf,wavg(LO,SM),agf(LO,A,PJ,OK)]);XT=np.hstack([feats(LT,adjT,compT,posT),nb(LT,8),SMTf,wavg(LT,SMT),agf(LT,AT,PJT,OKT)])
o1,p1=run(X,XT);print("stage1",round(auc(y,o1),4),flush=True)
cur,curT,best=(o1,p1),None,None
for st in(2,3):
    l,lt=lg(cur[0])[:,None],lg(cur[1])[:,None]
    X2=np.hstack([X,feats(l,adj,comp,pos),nb(l,8),wavg(l,SM),agf(l,A,PJ,OK)]);XT2=np.hstack([XT,feats(lt,adjT,compT,posT),nb(lt,8),wavg(lt,SMT),agf(lt,AT,PJT,OKT)])
    cur=run(X2,XT2);print("stage",st,round(auc(y,cur[0]),4),flush=True)
    pd.DataFrame({"id":te.id,"label":cur[1]}).to_csv(f"submission_v17_s{st}.csv",index=False)

np.save("oof_v17.npy",cur[0])
