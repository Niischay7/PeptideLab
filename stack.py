import numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
tr=pd.read_csv("train.csv");te=pd.read_csv("test.csv");S=tr.sequence.values;T=te.sequence.values;y=tr.label.values
X=np.load("X.npy")
exec(open("eval3.py").read().split("X=np.array")[0].split("tr=pd")[0])
def knnfeat(Q,R,yr,self_ex,k):
    cv=CountVectorizer(analyzer="char",ngram_range=(k,k),binary=True,lowercase=False).fit(R)
    A=cv.transform(R).astype(np.float32).tocsr(); B=cv.transform(Q).astype(np.float32).tocsr()
    na=np.asarray(A.sum(1)).ravel(); out=[]
    for st in range(0,B.shape[0],2000):
        Sim=(B[st:st+2000]@A.T).toarray()
        Sim/=np.sqrt(np.maximum(na,1))[None,:]*np.sqrt(max(1,1))  # mild normalisation
        if self_ex: Sim[np.arange(Sim.shape[0]),np.arange(st,st+Sim.shape[0])]=-1
        for K in (3,10,30):
            idx=np.argpartition(-Sim,K,1)[:,:K]; s=np.take_along_axis(Sim,idx,1); w=np.maximum(s,0)**2+1e-4
            out.append((w*yr[idx]).sum(1)/w.sum(1))
        out.append(Sim.max(1))
        # label of the single best neighbour
        out.append(yr[Sim.argmax(1)])
    n=B.shape[0]; per=len(out)//((n+1999)//2000)
    return np.vstack([np.column_stack(out[i*per:(i+1)*per]) for i in range(len(out)//per)])
F=[];FT=[]
for k in (3,4,5):
    F.append(knnfeat(S,S,y,True,k)); FT.append(knnfeat(T,S,y,False,k)); print("k",k,"done",flush=True)
F=np.hstack(F);FT=np.hstack(FT);np.save("F.npy",F);np.save("FT.npy",FT)
XF=np.hstack([X,F])
for name,M in (("comp",X),("knn",F),("both",XF)):
    o=np.zeros(len(y))
    for a,b in KFold(5,shuffle=True,random_state=1).split(M):
        o[b]=H(max_iter=300,learning_rate=.05,max_depth=5,l2_regularization=5).fit(M[a],y[a]).predict_proba(M[b])[:,1]
    print(name,"random-CV AUC",round(roc_auc_score(y,o),4),flush=True)
