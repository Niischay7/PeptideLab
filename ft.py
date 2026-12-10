import torch,numpy as np,pandas as pd,sys,torch.nn as nn
from transformers import AutoTokenizer,AutoModel
from sklearn.metrics import roc_auc_score as auc
name,mode,EP,LR=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4])  # mode: val | full
torch.manual_seed(0);dev="mps"
tr=pd.read_csv("train.csv");te=pd.read_csv("test.csv");S=tr.sequence.values;y=tr.label.values.astype(np.float32);n=len(y)
tok=AutoTokenizer.from_pretrained(name)
enc=lambda s:tok(list(s),return_tensors="pt",padding=True)["input_ids"]
class M(nn.Module):
    def __init__(s):
        super().__init__();s.b=AutoModel.from_pretrained(name);d=s.b.config.hidden_size
        s.h=nn.Sequential(nn.Dropout(.2),nn.Linear(19*d,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,1))
    def forward(s,ids):
        h=s.b(input_ids=ids,attention_mask=(ids!=tok.pad_token_id).long()).last_hidden_state
        return s.h(h[:,:19].flatten(1)).squeeze(-1)
blk=np.arange(n)//300;va=(blk%5==0) if mode=="val" else np.zeros(n,bool);tri=np.where(~va)[0]
ids=enc(S);m=M().to(dev)
opt=torch.optim.AdamW([{"params":m.b.parameters(),"lr":LR},{"params":m.h.parameters(),"lr":1e-3}],weight_decay=.01)
steps=EP*(len(tri)//32);sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[LR,1e-3],total_steps=steps,pct_start=.1)
def pred(I):
    m.eval();o=[]
    with torch.no_grad():
        for i in range(0,len(I),256):o.append(torch.sigmoid(m(I[i:i+256].to(dev))).cpu().numpy())
    return np.concatenate(o)
for ep in range(EP):
    m.train();p=np.random.permutation(tri);L=0
    for i in range(0,len(p)-31,32):
        b=p[i:i+32];loss=nn.functional.binary_cross_entropy_with_logits(m(ids[b].to(dev)),torch.tensor(y[b]).to(dev))
        opt.zero_grad();loss.backward();opt.step();sch.step();L+=loss.item()
    msg=f"ep{ep} loss {L/(len(p)//32):.4f}"
    if mode=="val":pv=pred(ids[va]);msg+=f" val AUC {auc(y[va],pv):.4f}"
    print(msg,flush=True)
if mode=="full":
    pt=pred(enc(te.sequence.values));np.save("ft_test_"+name.split("/")[1]+".npy",pt);print("saved")
