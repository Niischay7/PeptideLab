import numpy as np,pandas as pd,scipy.sparse as sp,sys
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
tr=pd.read_csv("train.csv");S=tr.sequence.values;y=tr.label.values;n=len(y)
base=np.load("oof_base.npy");prior=np.log(base/(1-base))
blk=np.arange(n)//300
def graph(seqs,k,thr,order_w):
    M=CountVectorizer(analyzer="char",ngram_range=(k,k),binary=True,lowercase=False).fit_transform(seqs).astype(np.float32).tocsr()
    W=(M@M.T).tocsr();W.setdiag(0);W.eliminate_zeros();W.data[W.data<thr]=0;W.eliminate_zeros()
    W.data=W.data/ (17-k+1)
    if order_w:
        m=len(seqs);o=sp.diags([np.ones(m-1)*order_w,np.ones(m-2)*order_w*.7],[1,2],shape=(m,m));W=W+o+o.T
    return W
def run(k,thr,ow,alpha,it=30):
    W=graph(S,k,thr,ow);d=np.asarray(W.sum(1)).ravel()+1e-9;P=sp.diags(1/d)@W
    out=np.zeros(n)
    for a,b in GroupKFold(5).split(S,y,blk):
        f0=prior.copy();f0=f0*0;lab=np.zeros(n,bool);lab[a]=True
        f0[a]=2*y[a]-1; pri=prior*0.3
        f=np.where(lab,f0,pri)
        for _ in range(it):
            g=(1-alpha)*pri+alpha*(P@f); f=np.where(lab,f0,g)
        out[b]=f[b]
    return out
for k,thr,ow,al in [(5,1,0,.9),(5,3,0,.9),(4,3,0,.9),(5,1,.5,.9),(5,3,.5,.95),(4,5,.5,.95)]:
    o=run(k,thr,ow,al);print(k,thr,ow,al,round(auc(y,o),4),flush=True)
