"""Absolute-shell ELU KNEEP on P3 with the 64x64 thermal square (no spring).
Usage: python scripts/thermal_kneep.py ../KNEEP global 5 6 7
       python scripts/thermal_kneep.py ../KNEEP site 5 6 7
"""
import argparse
import sys
import time
from pathlib import Path
from dataclasses import asdict
import torch
import numpy as np
from saou_thermal_square import L, N, dt, tensor, realspace, make_annular_shells

parser=argparse.ArgumentParser()
parser.add_argument("kneep",type=Path)
parser.add_argument("mode",choices=["global","site"])
parser.add_argument("seeds",nargs="+",type=int)
parser.add_argument("--antithetic",action="store_true",help="Score paired test transitions from existing checkpoints only")
parser.add_argument("--extend",action="store_true",help="Compare best initial weights with low LR refinement and fresh batches")
parser.add_argument("--gain", action="store_true",
                    help="Frozen site model with the first-order symmetrized scale ratio in each shell convolution")
args=parser.parse_args()
sys.path.insert(0,str(args.kneep.resolve()))
from scripts.saou_temperature import ExperimentConfig
from utils.training import train_model
from shell_force import ShellForceKNEEP2D

cfg=ExperimentConfig()
out=Path("thermal_elu")
out.mkdir(exist_ok=True)
start=time.monotonic()
def log(*args):
    print(round(time.monotonic()-start,1),*args,flush=True)

def process():
    x=torch.arange(N,device="cuda")
    y,x=x//L,x%L
    T=1+2*((y>=16)&(y<48)&(x>=16)&(x<48)).double()
    idx=((y[:,None]-y)%L*L+(x[:,None]-x)%L).int()
    w=np.zeros((L,L))
    p=cfg.parameters[2]
    assert (p.omega0,*p.amplitudes)==(.6,0.,.3,0.,.3)
    w[0,0]=p.omega0
    for sh in make_annular_shells([1,2,3,4],p.amplitudes):
        for offset,wt in zip(sh.offsets,sh.weights):
            w[offset]+=sh.amplitude*wt
            w[0,0]-=sh.amplitude*wt
    lam=-1+1j*torch.fft.fft2(tensor(w)).real.flatten()
    temp=torch.fft.fft2(T.reshape(L,L),norm="forward").flatten()[idx]
    den=lam[:,None]+lam.conj()
    Cq=-4*temp/den
    C=realspace(Cq)
    root=torch.linalg.cholesky(C)
    step=torch.exp(lam*dt)
    noise=torch.linalg.cholesky(realspace(-torch.expm1(den*dt)*Cq))
    # Exact conditional mean of (Y-X)/dt given the midpoint. Test only.
    lag=realspace(step[:,None]*Cq)
    mid=C/2+(lag+lag.mH)/4
    cross=(lag-lag.mH)/(2*dt)
    H=torch.linalg.solve(mid,cross,left=False)
    # The reference map is the continuous-time probability-current EPR.
    A=realspace(lam[:,None]*Cq+2*temp)
    V=torch.linalg.solve(C,A,left=False)
    exact=(A*V.conj()).real.sum(1)/T
    assert abs(exact.sum().item()-70.55069191486504)<1e-6
    return (root.cfloat(),noise.cfloat(),step.cfloat().view(1,L,L),H.cfloat(),
            exact.view(L,L).cpu().numpy(),T.view(L,L).cpu().numpy())

root,noise,step,H,truth,temp=process()
torch.cuda.empty_cache()
def channels(z):
    return torch.view_as_real(z).movedim(-1,1)

@torch.no_grad()
def data(count,seed,batch,both=False):
    rng=torch.Generator(device="cuda").manual_seed(seed)
    def normal():
        return torch.randn(N,batch,generator=rng,dtype=torch.complex64,device="cuda")
    for _ in range(count//batch):
        x=(root@normal()).T.contiguous().reshape(-1,L,L)
        mu=torch.fft.ifft2(step*torch.fft.fft2(x))
        eta=(noise@normal()).T.contiguous().reshape(-1,L,L)
        for sign in ((1,-1) if both else (1,)):
            yield torch.stack([channels(x),channels(mu+sign*eta)],1)

def dataset(count,seed):
    video=torch.empty(count,2,2,L,L)
    moments=torch.zeros(2,2,L,L,dtype=torch.float64,device="cuda")
    for i,pair in enumerate(data(count,seed,1024)):
        video[i*1024:(i+1)*1024].copy_(pair)
        moments[0]+=pair.sum((0,1),dtype=torch.float64)
        moments[1]+=pair.square().sum((0,1),dtype=torch.float64)
    m,s=moments.cpu()/(count*2)
    if args.mode=="global":
        m,s=m.mean((1,2),keepdim=True),s.mean((1,2),keepdim=True)
    else:
        # Isotropic local scale; estimate from training samples alone.
        m=m.mean((1,2),keepdim=True)
        s=s.mean(0,keepdim=True).expand(2,-1,-1)
    scale=(s-m.square()).sqrt()
    return video,(m.expand_as(scale).float()[None,None],scale.float()[None,None])

@torch.no_grad()
def evaluate(model,mean,std,seed):
    model.eval()
    mean,std=mean.cuda(),std.cuda()
    acc=torch.zeros(2,5,L,L,device="cuda",dtype=torch.float64)
    vals=[]
    for pair in data(131072,729,256):
        z=(pair-mean)/std
        f=model(z,return_forces=True)/(N*std)
        m=torch.view_as_complex(pair.mean(1).movedim(1,-1).contiguous())
        cond=channels((H@m.reshape(-1,N).T).T.contiguous().reshape(-1,L,L))
        raw=(f*((pair[:,1]-pair[:,0])/dt)[:,None]).sum(2)
        rb=(f*cond[:,None]).sum(2)
        vals.append(torch.stack([raw.sum((1,2,3)),rb.sum((1,2,3))],1))
        acc[0]+=raw.sum(0,dtype=torch.float64)
        acc[1]+=rb.sum(0,dtype=torch.float64)
    vals=torch.cat(vals)
    raw,rb=(acc/len(vals)).cpu().numpy()
    np.savez_compressed(out/f"{args.mode}_{seed}.npz",truth=truth,T=temp,raw=raw,conditional=rb,
                        rates=vals.cpu().numpy(),dt=dt)
    log("test",seed,"raw / conditional rates",vals.mean(0).tolist(),"SE",(vals.std(0)/len(vals)**.5).tolist(),
        "theory",truth.sum(),"shells",rb.sum((1,2)))

log("model",args.mode,asdict(cfg.training))
@torch.no_grad()
def antithetic(model,mean,std,seed):
    # Independent test set. Use only KNEEP's own local scores (no H or truth).
    model.eval()
    mean,std=mean.cuda(),std.cuda()
    acc=torch.zeros(5,L,L,dtype=torch.float64,device="cuda")
    totals=[]
    for pair in data(131072,730,256,both=True):
        scores=model((pair-mean)/std,return_maps=True)/(dt*N)
        acc+=scores.sum(0,dtype=torch.float64)
        totals.append(scores.sum((1,2,3)))
    rates=torch.stack(totals).view(-1,2,256).mean(1).flatten()
    maps=(acc/(2*len(rates))).cpu().numpy()
    assert abs(maps.sum()-rates.mean().item())<1e-4
    log("antithetic",seed,rates.mean().item(),rates.std().item()/len(rates)**.5)
    np.savez_compressed(out/f"{args.mode}_{seed}_paired.npz",maps=maps,rates=rates.cpu().numpy())

def extend(seed, train, val):
    from utils.training import _alpha_terms
    import math
    name=f"{args.mode}_{seed}"
    final=out/f"{name}_refit.pt"
    if (out/f"{name}_refit_paired.npz").exists():
        return
    ck=torch.load(out/f"{name}.pt",map_location="cpu",weights_only=False)
    model=ShellForceKNEEP2D(hidden_channels=64,hidden_layers=3,max_distance=4,activation="elu").cuda()
    mean,std=ck["mean"].cuda(),ck["std"].cuda()
    model.load_state_dict(ck["model"])
    if not final.exists():
        optim=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
        best=float("inf")
        record=[]
        rng=torch.Generator().manual_seed(seed+1800)
        fresh=data(512*1500,2800+seed,512)
        @torch.no_grad()
        def check():
            model.eval()
            losses=[]
            for batch in val.split(512):
                losses.append(_alpha_terms(model((batch.cuda()-mean)/std).sum(1),-.5))
            return torch.cat(losses).double().mean().item()
        for i in range(2501):
            if i:
                model.train()
                if i<=1000:
                    pair=train[torch.randint(len(train),(512,),generator=rng)].cuda()
                else:
                    pair=next(fresh)
                    optim.param_groups[0]["lr"]=1.e-5+4.5e-5*(1+math.cos(math.pi*(i-1000)/1500))
                optim.zero_grad(set_to_none=True)
                loss=_alpha_terms(model((pair-mean)/std).sum(1),-.5).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optim.step()
            if i%100==0:
                value=check()
                log("refit",seed,i,value)
                if i==0:
                    assert abs(value-min(ck["val"]))<2.e-5, (value,min(ck["val"]))
                record.append(value)
                if value < best:
                    best=value
                    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                    picked=i
        save=dict(model=state,mean=ck["mean"],std=ck["std"],val=record,history=list(range(0,2501,100)),
                  best=picked,seed=seed,original_best=ck["best"],mode=args.mode)
        torch.save(save,final.with_suffix(".tmp"))
        final.with_suffix(".tmp").replace(final)
    chosen=torch.load(final,map_location="cpu",weights_only=False)
    log("chosen",seed,chosen["best"])
    model.load_state_dict(chosen["model"])
    antithetic(model,mean,std,f"{seed}_refit")

if args.gain:
    # In locally whitened coordinates the skew part of the transformed drift
    # has pair factor (s_i/s_j + s_j/s_i)/2. This approximation is not a
    # coordinate transformation of the learned force. Keep each bias once.
    from shell_force import ShellAbsoluteConv2d
    from unittest.mock import patch
    from torch.nn import functional as F
    assert args.mode=="site"
    def balanced(self,x):
        w=self.weight*self.mask
        def proj(u):
            return F.conv2d(F.pad(u,(self.radius,)*4,mode="circular"),w)
        return .5*(scale*proj(x/scale)+proj(x*scale)/scale)+self.bias[None,:,None,None]
    for seed in args.seeds:
        for stage in ["","_refit"]:
            key=f"{seed}{stage}"
            src=out/f"site_{key}.pt"
            if not src.exists() or (out/f"site_{key}_gain_paired.npz").exists():
                continue
            ck=torch.load(src,map_location="cpu",weights_only=True)
            scale=ck["std"].cuda().mean(2).reshape(1,1,L,L)
            net=ShellForceKNEEP2D(hidden_channels=64,hidden_layers=3,max_distance=4,activation="elu").cuda()
            net.load_state_dict(ck["model"])
            with patch.object(ShellAbsoluteConv2d,"forward",balanced):
                antithetic(net,ck["mean"],ck["std"],f"{key}_gain")
            del net
    sys.exit(0)

if args.extend:
    train,_=dataset(262144,727)
    val,_=dataset(16384,728)
    for seed in args.seeds:
        extend(seed,train,val)
    log("finished")
    sys.exit(0)

if not args.antithetic:
    train,norm=dataset(262144,727)
    val,_=dataset(16384,728)
    log("training data ready",norm[1].min().item(),norm[1].max().item())
for seed in args.seeds:
    dest=out/f"{args.mode}_{seed}.pt"
    if args.antithetic and not dest.exists():
        raise FileNotFoundError(dest)
    suffix="_paired" if args.antithetic else ""
    if (out/f"{args.mode}_{seed}{suffix}.npz").exists():
        continue
    if not dest.exists():
        def progress(h):
            log("validation",seed,h["iteration"][-1],h["validation"][-1])
        res=train_model(train,val,cfg.training,model_seed=seed,device="cuda",hidden_channels=cfg.hidden_channels,
            hidden_layers=cfg.hidden_layers,max_distance=4,activation=cfg.activation,progress=False,
            normalization=norm,history_callback=progress)
        log("selected",seed,res.best_iteration,res.best_validation_loss)
        torch.save(dict(model=res.model.state_dict(),mean=res.mean,std=res.std,best=res.best_iteration,
            val=res.validation_losses,history=res.history_iterations,train=res.train_losses,seed=seed,
            mode=args.mode,config=asdict(cfg)),dest.with_suffix(".tmp"))
        dest.with_suffix(".tmp").replace(dest)
        del res
    saved=torch.load(dest,weights_only=False,map_location="cpu")
    model=ShellForceKNEEP2D(hidden_channels=64,hidden_layers=3,max_distance=4,activation="elu").cuda()
    model.load_state_dict(saved["model"])
    (antithetic if args.antithetic else evaluate)(model,saved["mean"],saved["std"],seed)
    del model
log("done")

