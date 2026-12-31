"""Exploratory, no training. Control: the same scalar code on the plain logits, on what class means leave, and on what image means leave. 30 of 300 epochs of crops."""
import sys; sys.path[:0]=['src','.']
import torch, math, numpy as np, scripts.diagnose_imagenet_labels as d
from ctq_kd.core import _gaussian_lloyd_max_codebook
torch.set_num_threads(3); z,i,j,w,fit=d.load(); t=torch.load("results/lpld_tables.pt"); ci,cj=i//10,j//10
bk={b:_gaussian_lloyd_max_codebook(b) for b in range(1,7)}; D=[1.]+[float(bk[b][2]) for b in range(1,7)]; zh=z[~fit]
def kl(a,T): p=torch.softmax(zh/T,1); return T*T*float((p*(torch.log_softmax(zh/T,1)-torch.log_softmax(a/T,1))).sum(1).mean())
R=.29952
for name,base,fixed in (("no averages",z[fit].mean(0).expand_as(z),.002),("class means",w[:,None]*t["class"][ci]+(1-w)[:,None]*t["class"][cj],1.004),("image means",w[:,None]*t["image"][i]+(1-w)[:,None]*t["image"][j],10.04)):
    e=z-base; f,h=e[fit],e[~fit]; lam,V=torch.linalg.eigh((f.T@f/len(f)).double()); lam=lam.clamp_min(1e-9).flip(0).numpy(); V=V.flip(1).float(); x=h@V
    for B in (4,8,16,32,64,96):
        bits=np.zeros(1000,int); gain=lam*(D[0]-D[1])
        for _ in range(8*B): k=int(gain.argmax()); bits[k]+=1; gain[k]=lam[k]*(D[bits[k]]-D[bits[k]+1]) if bits[k]<6 else -1
        y=torch.zeros_like(x)
        for k in np.nonzero(bits)[0]:
            lv,th,_=bk[int(bits[k])]; s=math.sqrt(lam[k]); y[:,k]=s*torch.tensor(lv,dtype=torch.float32)[torch.bucketize(x[:,k].contiguous()/s,torch.tensor(th,dtype=torch.float32))]
        a=base[~fit]+y@V.T; n=int((bits>0).sum()); print(f"{name:12s} {B:3d} B/crop  total {fixed+n*.002+B*R:5.1f} MB  KL T20 {kl(a,20.):.3f}  T2 {kl(a,2.):.3f}",flush=True)
