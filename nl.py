import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold,KFold
from sklearn.metrics import roc_auc_score as auc
tr=pd.read_csv("train.csv");S=tr.sequence.values;y=tr.label.values;n=len(y)
E=np.load("esm_train.npy");blk=np.arange(n)//300
def cv(mk,X,name,sp):
    o=np.zeros(n)
    for a,b in sp.split(X,y,blk):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
    print(name,round(auc(y,o),4),flush=True)
for nm,sp in(("block",GroupKFold(5)),("random",KFold(5,shuffle=True,random_state=0))):
    cv(lambda:H(max_iter=300,learning_rate=.05,max_depth=5),E,nm+" HGB esm",sp)
    cv(lambda:make_pipeline(StandardScaler(),MLPClassifier((256,),alpha=1,early_stopping=True,max_iter=200)),E,nm+" MLP esm",sp)
