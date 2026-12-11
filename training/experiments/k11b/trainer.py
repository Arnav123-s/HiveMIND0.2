"""Thin K1 trainer adapter: same Tiny, all-position CE, CPU MuonBiVote.

The only training-path behavioral departure from K9 is the locked v5 clock:
extra updates reuse the preceding ordinary schedule index. Actual AdamW and
vote/counter state still advance. No source or label is rewritten.
"""
import copy
import math
import os
import random
import resource
import time
from . import data, gates


def setup_torch(device):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2 if device=='cuda' else 4)
    torch.set_num_interop_threads(1)
    if device=='cuda':
        gates.require(('COLAB_RELEASE_TAG' in os.environ or 'COLAB_GPU' in os.environ) and torch.cuda.is_available() and torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0),'one Colab T4 required')
    return torch


def expected_params(dim): return 36*dim*dim+318*dim

def ns(): return time.monotonic_ns()
def peak_host(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 # Linux bytes


class Trainer:
    def __init__(self, torch, seed, dim, device):
        from training.experiments import micro_lab as ml
        self.torch=torch; self.ml=ml; self.seed=seed; self.dim=dim; self.device=device
        random.seed(seed); torch.manual_seed(seed)
        if device=='cuda': torch.cuda.manual_seed_all(seed)
        self.data_rng=random.Random(seed)
        self.model=ml.Tiny(d=dim,layers=3,heads=4)
        self.tr=ml.BiVote(self.model,gamma=.98,tau=64,ortho=True,total_steps=data.TOTAL,seed=seed)
        self.live=copy.deepcopy(self.model).cuda() if device=='cuda' else self.model
        self.config={'seed':seed,'dim':dim,'layers':3,'heads':4,'gamma':.98,'tau':64,'total':data.TOTAL,'context':8,'batch':64,'clock':'ordinary'}
        self.actual_updates=0
        gates.require(sum(p.numel() for p in self.model.parameters())==expected_params(dim),'registered parameter count mismatch')
        self.sync()

    def sync_device(self):
        if self.device=='cuda': self.torch.cuda.synchronize()

    def sync(self):
        if self.device=='cuda': self.live.load_state_dict(self.model.state_dict())
        self.sync_device()

    def tensor(self,payload):
        gates.require(len(payload)%data.WIDTH==0,'wrong payload width')
        return self.torch.frombuffer(bytearray(payload),dtype=self.torch.uint8).view(-1,data.WIDTH).to(device=self.device,dtype=self.torch.long)

    def state(self):
        s=self.ml._cell_state(self.model,self.tr,self.data_rng,self.config,self.tr.step_n,[])
        s['actual_optimizer_updates']=self.actual_updates
        s['cuda_rng']=self.torch.cuda.get_rng_state_all() if self.device=='cuda' else []
        return s

    def digest(self):
        # Nest so the upstream digest does NOT exclude the top-level Python RNG.
        self.sync_device()
        return self.ml._state_digest({'full_state':self.state()})

    def snapshot(self): return copy.deepcopy(self.state())

    def restore(self,s):
        self.ml._restore_cell(copy.deepcopy(s),self.model,self.tr,self.data_rng,self.config)
        self.actual_updates=s['actual_optimizer_updates']
        if self.device=='cuda': self.torch.cuda.set_rng_state_all(s['cuda_rng'])
        self.tr.install(); self.sync()

    def update(self,payload,tick,*,extra=False,prediction=False):
        from torch.nn import functional as F
        torch=self.torch; t=self.tr
        gates.require(len(payload)==data.BATCH*data.WIDTH,'train batch shape mismatch')
        gates.require(t.step_n==(tick if extra else tick-1),'ordinary schedule clock mismatch before update')
        prev_flips=t.total_flip_count
        t.begin(); self.live.train(); self.live.zero_grad(set_to_none=True)
        x=self.tensor(payload); logits=self.live(x[:,:-1])
        p=bytes(logits.detach()[:,-1].argmax(-1).cpu().tolist()) if prediction else None
        loss=F.cross_entropy(logits.reshape(-1,self.ml.VOCAB),x[:,1:].reshape(-1))
        gates.require(torch.isfinite(loss).item(),'nonfinite all-position CE')
        loss.backward()
        if self.device=='cuda':
            for cpu_p,gpu_p in zip(self.model.parameters(),self.live.parameters()):
                cpu_p.grad=None if gpu_p.grad is None else gpu_p.grad.detach().cpu()
        if extra:
            # finish increments step_n BEFORE reading eta. Set the pre-increment
            # value so that it reads the same eta/done as the previous ordinary
            # update. PWM/servo/freeze/phased schedules are off in K1; no weights,
            # counters, optimizer state or RNG are reset.
            t.step_n=tick-1
        t.finish(self.model,done=tick/t.total)
        self.actual_updates+=1
        self.sync()
        gates.require(t.step_n==tick and t.t==tick,'schedule advanced on extra')
        v=float(loss.detach())
        return {'loss':v,'bpb':v/math.log(2),'flips_total':t.total_flip_count,'change_count':t.total_flip_count-prev_flips,
                'schedule_tick':tick,'schedule_eta':t.eta0+(t.eta_min-t.eta0)*min(1.,tick/t.total),
                'optimizer_step':self.actual_updates,'prediction_hex':p.hex() if p is not None else None}

    def evaluate(self,tensor,*,bpb=True):
        torch=self.torch
        from torch.nn import functional as F
        was_training=self.live.training; self.live.eval()
        preds=bytearray(); total=0.
        try:
            with torch.no_grad():
                for i in range(0,len(tensor),512):
                    x=tensor[i:i+512]; logits=self.live(x[:,:-1])[:,-1]
                    preds.extend(logits.argmax(-1).cpu().tolist())
                    if bpb: total+=float(F.cross_entropy(logits,x[:,-1],reduction='none').double().sum().cpu())
        finally:
            self.live.train(was_training)
        self.sync_device()
        return bytes(preds), total/(len(tensor)*math.log(2)) if bpb else None
