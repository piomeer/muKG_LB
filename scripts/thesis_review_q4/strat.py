import sys,random,json
from collections import defaultdict
import torch
sys.path.insert(0,'/home/mahe/muKG_LB/src/py')
from experiments.formal_v1 import data,core
from experiments.formal_v1.mechanism_sampling import PolicySampler
P='/home/mahe/muKG_LB/src/py/data/FB15K237'
d=data.load(P); n,R=d['entities'],d['relations']; train=d['train']
hr=defaultdict(set);rt=defaultdict(set)
for h,r,t in train: hr[(h,r)].add(t); rt[(r,t)].add(h)
tph=defaultdict(list);hpt=defaultdict(list)
for (h,r),s in hr.items(): tph[r].append(len(s))
for (r,t),s in rt.items(): hpt[r].append(len(s))
cat={}
for r in range(R):
    a=sum(tph[r])/len(tph[r]); b=sum(hpt[r])/len(hpt[r])
    cat[r]=('1' if b<1.5 else 'N')+'-'+('1' if a<1.5 else 'N')
m=core.TransE(n,R).cuda(); m.load_state_dict(torch.load('model.pt')); m.eval()
random.seed(2); B=torch.tensor(random.sample(train,20000)).cuda()
out={}
with torch.no_grad():
  ng=torch.cat([PolicySampler(n,R,150,train,'M00',seed=9,device='cuda').generate(B[i:i+5000]) for i in range(0,20000,5000)])
  z=m(ng[:,:,0],ng[:,:,1],ng[:,:,2]); w=torch.softmax(-2*z,-1); hs=w[:,:75].sum(-1)
  ess=1/(w**2).sum(-1)
  cs=[cat[r] for r in B[:,1].tolist()]
  for c in ['1-1','1-N','N-1','N-N']:
    idx=torch.tensor([i for i,x in enumerate(cs) if x==c])
    if len(idx): out[c]={'rows':len(idx),'head_share_%':round(hs[idx].mean().item()*100,2),'ESS':round(ess[idx].mean().item(),2)}
  out['rel_count']={c:sum(1 for v in cat.values() if v==c) for c in ['1-1','1-N','N-1','N-N']}
print(json.dumps(out,indent=1))
