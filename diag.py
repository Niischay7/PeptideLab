import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score as auc
tr=pd.read_csv("train.csv");te=pd.read_csv("test.csv");y=tr.label.values
# train/test overlap via k-mer index (>=9 shared contiguous residues at consistent shift)
K=9;idx={}
for i,s in enumerate(tr.sequence.values):
    for j in range(len(s)-K+1):idx.setdefault(s[j:j+K],[]).append(i)
hit=sum(any(s[j:j+K] in idx for j in range(len(s)-K+1)) for s in te.sequence.values);print("test rows sharing a 9-mer with train:",hit,"of",len(te))
# within-train blocks: how often do CV blocks share 9-mers with other blocks
blk=np.arange(len(y))//300;sh=0
for i,s in enumerate(tr.sequence.values[:3000]):
    sh+=any(any(blk[k]!=blk[i] for k in idx.get(s[j:j+K],[])) for j in range(len(s)-K+1))
print("train rows (first 3000) sharing 9-mer with another block:",sh)
