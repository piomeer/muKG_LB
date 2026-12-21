import sys,random,json
import torch
sys.path.insert(0,'/home/mahe/muKG_LB/src/py')
from experiments.formal_v1 import data,core
from experiments.formal_v1.mechanism_sampling import PolicySampler
P='/home/mahe/muKG_LB/src/py/data/FB15K237'
d=data.load(P); n,R=d['entities'],d['relations']; train=d['train']
m=core.TransE(n,R).cuda(); m.load_state_dict(torch.load('model.pt')); m.eval()
random.seed(1); B=torch.tensor(random.sample(train,5000)).cuda()
res={}
with torch.no_grad():
  for g in ('M00','M10'):
    ng=PolicySampler(n,R,150,train,g,seed=7,device='cuda').generate(B)
    z=m(ng[:,:,0],ng[:,:,1],ng[:,:,2]); w=torch.softmax(-2*z,-1)
    head=(ng[:,:,0]!=B[:,None,0])
    ess=1/(w**2).sum(-1)
    r={'head_weight_share_%':round(((w*head).sum(-1)).mean().item()*100,2),'ESS_mean':round(ess.mean().item(),2)}
    if g=='M00':
      zh=z[:,:75];zt=z[:,75:]; r['mean_z_head']=round(zh.mean().item(),3); r['mean_z_tail']=round(zt.mean().item(),3)
      r['min_z_head']=round(zh.min(-1).values.mean().item(),3); r['min_z_tail']=round(zt.min(-1).values.mean().item(),3)
    res[g]=r
  one=torch.tensor([[140,43,141]]).cuda()
  for g in ('M00','M10'):
    ng=PolicySampler(n,R,150,train,g,seed=11,device='cuda').generate(one)
    z=m(ng[:,:,0],ng[:,:,1],ng[:,:,2])[0]; w=torch.softmax(-2*z,-1); head=(ng[0,:,0]!=140)
    top=torch.topk(w,5)
    res['ex_'+g]={'z_pos':round(m(one[:,0],one[:,1],one[:,2]).item(),3),'head_share_%':round((w*head).sum().item()*100,2),'ESS':round((1/(w**2).sum()).item(),2),
      'top5':[(round(w[i].item()*100,2),round(z[i].item(),3),'head' if head[i] else 'tail') for i in top.indices.tolist()]}
print(json.dumps(res,indent=1))
