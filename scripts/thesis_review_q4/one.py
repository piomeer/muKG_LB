import sys,random,json
import numpy as np,torch
sys.path.insert(0,'/home/mahe/muKG_LB/src/py')
from experiments.formal_v1 import data,core
from experiments.formal_v1.mechanism_sampling import PolicySampler
P='/home/mahe/muKG_LB/src/py/data/FB15K237'
d=data.load(P); n,R=d['entities'],d['relations']; train=d['train']; known=set(train)
rel=[l.split('\t')[0] for l in open(P+'/relation2id.txt').read().splitlines()[1:]]
ent=[l.split('\t')[0] for l in open(P+'/entity2id.txt').read().splitlines()[1:]]
g=rel.index('/people/person/gender')
from collections import Counter
c=Counter(t for h,r,t in train if r==g); print('gender tails',[(ent[t],k) for t,k in c.most_common(3)])
male=c.most_common(1)[0][0]
pos=next((h,r,t) for h,r,t in train if r==g and t==male)
print('pos',(ent[pos[0]],rel[pos[1]],ent[pos[2]]),pos)
print('per head: tails known for (h,gender,?)',sum(1 for h,r,t in train if h==pos[0] and r==g))
fmt=lambda x:(ent[x[0]],ent[x[2]],'known' if tuple(x) in known else 'ok')
K=6
for seed in range(200):
    random.seed(seed);np.random.seed(seed);log=[]
    def obs(p,i,corrupt,triples,negs,last): log.append({'try':i,'side':'head' if corrupt else 'tail','drawn':[fmt(x) for x in triples],'kept':0 if last else len(triples-known),'last':last})
    out=core.CPUSampler(n,K,train,observer=obs).generate(torch.tensor([pos]))
    sides={e['side'] for e in log}
    if len(log)>=2 and len(sides)==2: break
print('CPU seed',seed); [print(' ',e) for e in log]
print(' out',[fmt(x) for x in out[0].tolist()])
s=PolicySampler(n,R,K,train,'M10',seed=3,device='cuda',observe=True)
o=s.generate(torch.tensor([pos])).cpu()
print('GPU dir head?',bool(s.last_observation['directions'][0,0]),'rounds',s.last_observation['rounds'])
print(' out',[fmt(x) for x in o[0].tolist()])
