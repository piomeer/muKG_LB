import sys,random,json,time
import numpy as np,torch
sys.path.insert(0,'/home/mahe/muKG_LB/src/py')
from experiments.formal_v1 import data,core
from experiments.formal_v1.mechanism_sampling import PolicySampler
P='/home/mahe/muKG_LB/src/py/data/FB15K237'
d=data.load(P); n,R=d['entities'],d['relations']; train=d['train']; known=set(train)
rel=[l.split('\t')[0] for l in open(P+'/relation2id.txt').read().splitlines()[1:]]
ent=[l.split('\t')[0] for l in open(P+'/entity2id.txt').read().splitlines()[1:]]
random.seed(0);np.random.seed(0);torch.manual_seed(0)
# 1) batch-level stats of conventional sampler, B=5000,K=150
batch=torch.tensor(random.sample(train,5000))
log=[]
def obs(pos,i,corrupt,triples,negs,last): log.append((pos,i,corrupt,len(triples),len(triples-known),last))
t0=time.time(); neg=core.CPUSampler(n,150,train,observer=obs).generate(batch); dt=time.time()-t0
hs=(neg[:,:,0]!=batch[:,None,0]); ts=(neg[:,:,2]!=batch[:,None,2])
mixed=(hs.any(1)&ts.any(1)).float().mean().item()
tries=torch.tensor([max(i for p,i,*_ in log if p==tuple(b)) for b in batch.tolist()])
known_in=sum(tuple(x) in known for x in neg.reshape(-1,3).tolist())
dup=sum(len(r)-len(set(map(tuple,r))) for r in neg.tolist())
print(json.dumps({'cpu_time_s':round(dt,3),'mixed_row_frac':mixed,'tries_hist':torch.bincount(tries).tolist(),'known_in_output':known_in,'dup_slots':dup}))
# 2) proposed M10 on same batch
s=PolicySampler(n,R,150,train,'M10',seed=501,device='cuda',observe=True)
torch.cuda.synchronize();t0=time.time();neg2=s.generate(batch);torch.cuda.synchronize();dt2=time.time()-t0
neg2=neg2.cpu();hs2=(neg2[:,:,0]!=batch[:,None,0]);ts2=(neg2[:,:,2]!=batch[:,None,2])
print(json.dumps({'gpu_time_s':round(dt2,4),'mixed_row_frac':(hs2.any(1)&ts2.any(1)).float().mean().item(),
 'head_rows':s.last_observation['directions'][:,0].float().mean().item(),'rounds':s.last_observation['rounds'],
 'known_in_output':sum(tuple(x) in known for x in neg2.reshape(-1,3).tolist()),'dup_slots':sum(len(r)-len(set(map(tuple,r))) for r in neg2.tolist())}))
