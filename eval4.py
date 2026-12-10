import numpy as np, pandas as pd
exec(open("eval3.py").read().split("o1=cv")[0].split("X=np.array")[0])
X=np.load("X.npy")
def oofs(mk):
    o=np.zeros(len(y))
    for a,b in GroupKFold(5).split(X,y,g):
        o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
    return o
o=0.5*oofs(lambda:H(max_iter=200,learning_rate=.05,max_depth=4,l2_regularization=5))+0.5*oofs(lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000)))
print("base",roc_auc_score(y,o))
gm=pd.Series(o).groupby(g).transform("mean").values
pur=pd.Series(y).groupby(g).transform("mean").values
print("group label-mean AUC (purity)",roc_auc_score(y,pur))
for w in (.5,.8,1): print(w,roc_auc_score(y,(1-w)*o+w*gm))
te=pd.read_csv("test.csv"); T=te.sequence.values
ov=sum(any(T[i][sh:]==T[i+1][:-sh] for sh in range(1,4)) for i in range(len(T)-1)); print("test adj overlap",ov/len(T))
