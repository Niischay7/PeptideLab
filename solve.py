"""Peptide classification. Usage: python solve.py  (needs train.csv, test.csv in same dir)

Key observations about the data:
  * sequences are 17-mer sliding windows of proteins; consecutive rows overlap by 16 aa
  * so labels are strongly shared among windows from the same protein
  * CV must therefore be blocked (contiguous rows), or scores will be inflated
Model: TF-IDF k-mer logistic regression + k-mer-sharing kNN, blended, then
smoothed across test windows that overlap their neighbours (same protein).
"""
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

tr = pd.read_csv("train.csv"); te = pd.read_csv("test.csv")
Xs, y = tr.sequence.values, tr.label.values
Ts = te.sequence.values

def vec(): return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True, min_df=1)

def fit_predict(a_seq, a_y, b_seq):
    v = vec(); A = v.fit_transform(a_seq); B = v.transform(b_seq)
    lr = LogisticRegression(C=20, max_iter=2000).fit(A, a_y)
    p_lr = lr.predict_proba(B)[:, 1]
    # kNN on shared 5-mers (cosine on tf-idf of 5-mers): near-duplicate windows from same protein
    v5 = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), sublinear_tf=True)
    A5 = v5.fit_transform(a_seq); B5 = v5.transform(b_seq)
    S = (B5 @ A5.T).toarray()
    k = 10
    idx = np.argsort(-S, axis=1)[:, :k]
    w = np.take_along_axis(S, idx, 1) ** 2 + 1e-6
    p_knn = (w * a_y[idx]).sum(1) / w.sum(1)
    return p_lr, p_knn

def smooth(seqs, p, ids=None, shift_max=3, width=2):
    """Average predictions over adjacent rows that overlap (same protein), in id order."""
    order = np.argsort(ids) if ids is not None else np.arange(len(seqs))
    s = seqs[order]; q = p[order]; n = len(s)
    link = np.zeros(n - 1, bool)           # link[i]: row i and i+1 overlap
    for i in range(n - 1):
        for sh in range(1, shift_max + 1):
            if s[i][sh:] == s[i + 1][:-sh]: link[i] = True; break
    out = q.copy()
    for i in range(n):
        lo = i
        while lo > 0 and i - lo < width and link[lo - 1]: lo -= 1
        hi = i
        while hi < n - 1 and hi - i < width and link[hi]: hi += 1
        out[i] = q[lo:hi + 1].mean()
    res = np.empty_like(p); res[order] = out
    return res

r = lambda x: rankdata(x) / len(x)

# ---- blocked CV (contiguous blocks ~ proteins) ----
groups = np.arange(len(Xs)) // 400
oof_lr = np.zeros(len(y)); oof_kn = np.zeros(len(y))
for a, b in GroupKFold(5).split(Xs, y, groups):
    oof_lr[b], oof_kn[b] = fit_predict(Xs[a], y[a], Xs[b])
print("blocked CV AUC  LR :", roc_auc_score(y, oof_lr))
print("blocked CV AUC  kNN:", roc_auc_score(y, oof_kn))
for wgt in (0.3, 0.5, 0.7):
    bl = wgt * r(oof_lr) + (1 - wgt) * r(oof_kn)
    print(f"blend w_lr={wgt}: {roc_auc_score(y, bl):.4f}  smoothed: {roc_auc_score(y, smooth(Xs, bl)):.4f}")

# ---- final ----
p_lr, p_kn = fit_predict(Xs, y, Ts)
bl = 0.5 * r(p_lr) + 0.5 * r(p_kn)
final = smooth(Ts, bl, ids=te.id.values)
pd.DataFrame({"id": te.id, "label": final}).to_csv("submission.csv", index=False)
print("wrote submission.csv", len(final))
