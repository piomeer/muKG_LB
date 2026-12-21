import sys,random,json,time
import torch
sys.path.insert(0,'/home/mahe/muKG_LB/src/py')
from experiments.formal_v1 import data,core
from experiments.formal_v1.mechanism_sampling import PolicySampler
P='/home/mahe/muKG_LB/src/py/data/FB15K237'
d=data.load(P); n,R=d['entities'],d['relations']; train=d['train']; known=set(train)
ent=[l.split('\t')[0] for l in open(P+'/entity2id.txt').read().splitlines()[1:]]
pos=(140,43,141); K=6
for seed in range(1,400):
    s=PolicySampler(n,R,K,train,'M10',seed=seed,device='cuda',observe=True)
    o=s.generate(torch.tensor([pos])).cpu()
    if len(s.last_observation['rounds'])>1: break
print('GPU seed',seed,'head?',bool(s.last_observation['directions'][0,0]),s.last_observation['rounds'])
print(' out',[(ent[a],ent[c]) for a,b,c in o[0].tolist()])
torch.manual_seed(501)
m=core.TransE(n,R).cuda(); opt=torch.optim.Adam(m.parameters(),lr=0.0005)
smp=PolicySampler(n,R,150,train,'M10',seed=501,device='cuda')
T=torch.tensor(train); E=int(sys.argv[1]); t0=time.time()
for ep in range(E):
    perm=T[torch.randperm(len(T))]
    for i in range(0,len(T),5000):
        b=perm[i:i+5000]; ng=smp.generate(b); bc=b.cuda()
        p=m(bc[:,0],bc[:,1],bc[:,2]); q=m(ng[:,:,0],ng[:,:,1],ng[:,:,2])
        loss=core.adversarial_loss(p,q); opt.zero_grad(); loss.backward(); opt.step()
print('trained',E,'epochs',round(time.time()-t0,1),'s loss',loss.item())
torch.save(m.state_dict(),'model.pt')
