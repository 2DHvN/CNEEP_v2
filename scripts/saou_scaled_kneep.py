"""Scaled P3 thermal square. KNEEP takes only states, with one global scale per channel.
python scripts/saou_scaled_kneep.py ../KNEEP 5 6
"""
import argparse
from pathlib import Path
from dataclasses import asdict
import sys
import time
import math
import numpy as np
import torch
from saou_thermal_square import L,N,dt,tensor,make_annular_shells

parser=argparse.ArgumentParser()
parser.add_argument("kneep",type=Path)
parser.add_argument("seeds",type=int,nargs="+")
args=parser.parse_args()
sys.path.insert(0,str(args.kneep.resolve()))
from shell_force import ShellForceKNEEP2D
from scripts.saou_temperature import ExperimentConfig
from utils.training import train_model,_alpha_terms

out=Path("scaled_square")
out.mkdir(exist_ok=True)
config=ExperimentConfig()
tc=config.training
device=torch.device("cuda")
start=time.monotonic()
def log(*xs):
    print(round(time.monotonic()-start,1),*xs,flush=True)

def process():
    # z=x+iy, dz=(-I+iDW)z dt + sqrt(2D)dB. u=D^(-1/2)z used only for exact simulation.
    pos=torch.arange(N,device=device)
    y,x=pos//L,pos%L
    T=1+2*((y>=16)&(y<48)&(x>=16)&(x<48)).double()
    idx=((y[:,None]-y)%L*L+(x[:,None]-x)%L).int()
    radius=torch.maximum(torch.minimum(x,L-x),torch.minimum(y,L-y))[idx]
    w=np.zeros((L,L))
    p=config.parameters[2]
    assert (p.omega0,*p.amplitudes)==(.6,0.,.3,0.,.3)
    w[0,0]=p.omega0
    for sh in make_annular_shells(range(1,5),p.amplitudes):
        for off,wt in zip(sh.offsets,sh.weights):
            w[off]+=sh.amplitude*wt
            w[0,0]-=sh.amplitude*wt
    W=tensor(w).flatten()[idx]
    S=T.sqrt()
    H=S[:,None]*W*S
    A=-torch.eye(N,device=device,dtype=torch.double)+1j*T[:,None]*W
    # Stationary complex covariance is 2D. Check the Lyapunov equation.
    assert (A*T+T[:,None]*A.mH+2*torch.diag(T)).abs().max()<1.e-12
    rho=math.exp(-dt)
    M=rho*torch.matrix_exp(1j*dt*H)
    I=torch.eye(N,device=device,dtype=torch.double)
    assert (M@M.mH-rho*rho*I).abs().max()<2.e-10
    # Exact pair log ratio is Re[(v-u)^* (M-M^*) (u+v)/2]/(1-rho^2).
    diff=M-M.mH
    variance=-math.expm1(-2*dt)
    def shells(a):
        return torch.stack([(a*(radius==k)).sum(1) for k in range(5)]+[(a*(radius>4)).sum(1)]).view(6,L,L).cpu().numpy()
    finite=shells(diff.abs().square()/(variance*dt))
    continuous=shells(2*H.square())
    log("finite",finite.sum(),finite.sum((1,2)),"continuous",continuous.sum(),continuous.sum((1,2)))
    # Conditional increment / dt given the midpoint. Only for independent test diagnostics.
    midpoint=I+.5*(M+M.mH)
    cond=torch.linalg.solve(midpoint,diff/dt,left=False)
    return (M.cfloat(),S.float().reshape(1,L,L),math.sqrt(variance),finite,continuous,cond.cfloat())
M,S,noise_scale,truth,continuum,cond=process()
torch.cuda.empty_cache()
def apply(mat,u):
    return (mat@u.reshape(-1,N).T).T.contiguous().view(-1,L,L)
def real(z):
    return torch.view_as_real(z).movedim(-1,1)
def samples(count,seed,batch,paired=False):
    assert count%batch==0
    rng=torch.Generator(device=device).manual_seed(seed)
    def noise():
        return torch.randn((batch,L,L),dtype=torch.complex64,generator=rng,device=device)*math.sqrt(2)
    for _ in range(count//batch):
        u=noise()
        mu=apply(M,u)
        eps=noise_scale*noise()
        x=real(S*u)
        for sign in ((1,-1) if paired else (1,)):
            yield torch.stack([x,real(S*(mu+sign*eps))],1)

def dataset(count,seed):
    pairs=torch.empty(count,2,2,L,L)
    moments=torch.zeros(2,2,device=device,dtype=torch.double)
    for i,z in enumerate(samples(count,seed,1024)):
        pairs[1024*i:1024*(i+1)].copy_(z)
        moments[0]+=z.sum((0,1,3,4),dtype=torch.double)
        moments[1]+=z.square().sum((0,1,3,4),dtype=torch.double)
    mean,m2=(moments/(2*count*N)).view(2,1,1,2,1,1).cpu()
    return pairs,(mean.float(),(m2-mean.square()).sqrt().float())

@torch.no_grad()
def test(net,mean,std,seed,suffix):
    net.eval()
    mean,std=mean.cuda(),std.cuda()
    acc=torch.zeros(3,5,L,L,device=device,dtype=torch.double)
    totals=[]
    count=131072
    for i,pair in enumerate(samples(count,9730,256,True)):
        inputs=(pair-mean)/std
        # Undo the global change of coordinates and KNEEP spatial mean.
        f=net(inputs,return_forces=True)/(N*std)
        scores=(f*((pair[:,1]-pair[:,0])/dt)[:,None]).sum(2)
        acc[0]+=scores.sum(0,dtype=torch.double)
        totals.append(scores.sum((1,2,3)))
        if i%2==0:
            acc[1]+=scores.sum(0,dtype=torch.double)
            m=torch.view_as_complex(pair.mean(1).movedim(1,-1).contiguous())/S
            v=real(S*apply(cond,m))
            acc[2]+=(f*v[:,None]).sum((0,2),dtype=torch.double)
    paired,raw,conditional=(acc/count).cpu().numpy()
    paired=paired/2
    values=torch.stack(totals).view(-1,2,256).cpu().numpy()
    assert abs(values.mean(dtype=np.float64)-paired.sum())<1e-4
    log("score",seed,suffix,paired.sum(),raw.sum(),conditional.sum(),paired.sum((1,2)))
    np.savez_compressed(out/f"s{seed}_{suffix}.npz",paired=paired,raw=raw,conditional=conditional,
        finite=truth,continuous=continuum,rates=values,T=S.square().cpu().numpy()[0],dt=dt)

def refine(net,mean,std,seed,val):
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=tc.weight_decay)
    mean,std=mean.cuda(),std.cuda()
    @torch.no_grad()
    def check():
        net.eval()
        return torch.cat([_alpha_terms(net((v.cuda()-mean)/std).sum(1),tc.alpha)
                          for v in val.split(512)]).double().mean().item()
    best=check()
    losses=[best]
    selected=0
    state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    for i,pair in enumerate(samples(1500*512,50000+seed,512),1):
        net.train()
        optimizer.param_groups[0]["lr"]=1.e-5+4.5e-5*(1+math.cos(math.pi*i/1500))
        optimizer.zero_grad(set_to_none=True)
        loss=_alpha_terms(net((pair-mean)/std).sum(1),tc.alpha).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),tc.gradient_clip,error_if_nonfinite=True)
        optimizer.step()
        if i%100==0:
            value=check()
            log("fresh",seed,i,value)
            losses.append(value)
            if value<best:
                best=value
                selected=i
                state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    return state,losses,selected

train,norm=dataset(262144,9727)
val,_=dataset(16384,9728)
log("global std",norm[1].flatten().numpy())
for seed in args.seeds:
    init=out/f"s{seed}_base.pt"
    final=out/f"s{seed}_fresh.pt"
    kw=dict(hidden_layers=config.hidden_layers,hidden_channels=config.hidden_channels,
            activation=config.activation,max_distance=4)
    if not init.exists():
        def report(h):
            log("base",seed,h["iteration"][-1],h["validation"][-1])
        res=train_model(train,val,tc,seed,device,**kw,normalization=norm,progress=False,history_callback=report)
        torch.save(dict(model=res.model.state_dict(),mean=res.mean,std=res.std,seed=seed,params=kw,
            config=asdict(tc),best=res.best_iteration,history=res.history_iterations,val=res.validation_losses,
            train=res.train_losses),init.with_suffix(".tmp"))
        init.with_suffix(".tmp").replace(init)
        del res
    ck=torch.load(init,map_location="cpu",weights_only=True)
    net=ShellForceKNEEP2D(**kw).cuda()
    net.load_state_dict(ck["model"])
    if not (out/f"s{seed}_base.npz").exists():
        test(net,*norm,seed,"base")
    if not final.exists():
        state,losses,selected=refine(net,*norm,seed,val)
        assert abs(losses[0]-min(ck["val"]))<2e-5
        torch.save(dict(model=state,mean=norm[0],std=norm[1],seed=seed,params=kw,
            best=selected,history=list(range(0,1501,100)),val=losses),final.with_suffix(".tmp"))
        final.with_suffix(".tmp").replace(final)
    best=torch.load(final,map_location="cpu",weights_only=True)
    log("chosen",seed,ck["best"],best["best"])
    net.load_state_dict(best["model"])
    if not (out/f"s{seed}_fresh.npz").exists():
        test(net,*norm,seed,"fresh")
    del net
log("done")

