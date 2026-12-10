import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score as auc
exec(open("v10.py").read().split("adj=graph(list(tr")[0].replace("Z=np.load(\"base_cache.npz\");LO,LT=Z[\"LO\"],Z[\"LT\"]",""))
adj=graph(list(tr.sequence.values));comp,pos=layout(adj)
d=pd.DataFrame({"c":comp,"y":y});sz=d.groupby("c").y.transform("size").values;mean=d.groupby("c").y.transform("mean").values
pur=np.maximum(mean,1-mean)
bins=[(1,1),(2,2),(3,5),(6,15),(16,100)]
for lo,hi in bins:
    m=(sz>=lo)&(sz<=hi);print(f"size {lo}-{hi}: rows {m.sum()} ({m.mean():.0%})  mean purity {pur[m].mean():.3f}")
print("fraction of positives overall",y.mean(),"; pure comps(>=2):",(pd.Series(pur[sz>=2]).round(2)==1).mean())
# label change position within component: sorted by pos, number of label flips per component
fl=[];
for c,gdf in d.assign(p=pos).groupby("c"):
    if len(gdf)>=3:
        s=gdf.sort_values("p").y.values;fl.append((s[1:]!=s[:-1]).sum()/(len(s)-1))
print("avg label flip rate along protein segment (size>=3):",np.mean(fl))
