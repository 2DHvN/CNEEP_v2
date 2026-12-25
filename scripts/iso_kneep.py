"""Replay KNEEP test split, bin ISO force by max input offset around dphi."""
import numpy as np
import torch
from scripts.therm_lorentzian_gpu import Physics, LorentzianStepper, Path, root, cfg, device

dest = root/"iso_kneep"
dest.mkdir(exist_ok=True)
reference = np.loadtxt(root/"epr_recovery_vs_g.csv",delimiter=",",skiprows=1)
# Nonzero pairs in the 3x3 gradient have relative separation <=2.
shifts = [(y,x) for y in range(3) for x in range(-2,3) if y>0 or x>=0]


def shells(step, moments):
    # moments[d,a] = sum_tx w(x) u(x+a) u(x+a+d), last slice = sum_tx w(x) u(x) u(x+a).
    from lramb.stencils import DX
    p = np.fft.irfft2(step.base.active_ratio.cpu().numpy())
    n = len(p)
    a = np.minimum(np.arange(n),n-np.arange(n))
    radius = np.maximum.outer(a,a)
    result = np.zeros((3,n//2+1))
    for j,(dy,dx) in enumerate(shifts):
        def offset(v):
            return np.roll(v,(-dy,-dx),axis=(-2,-1))
        Q = np.zeros_like(p)
        for y,x in np.ndindex(3,3):
            if 0<=y+dy<3 and 0<=x+dx<3:
                weight = DX[y,x]*DX[y+dy,x+dx]+DX[x,y]*DX[x+dx,y+dy]
                Q += weight*np.roll(p,(y-1,x-1),axis=(0,1))
        centered = moments[j]-moments[-1]-offset(moments[-1])+moments[-1,:,0,0,None,None]
        bins = np.maximum(radius,offset(radius)).ravel()
        for m in range(3):
            result[m] += (1 if j==0 else 2)*np.bincount(bins,(centered[m]*Q).ravel())
    return result*step.base.lam


@torch.no_grad()
def replay(i):
    p = Physics(**cfg["conditions"][i])
    assert p.n==64 and p.dx==1 and p.dt==.01 and p.lam==-1
    step = LorentzianStepper(p,device=device,lramb_root=str(Path("../LRAMB").resolve()))
    x = torch.load(root/f"{i:03}.pt",map_location=device,weights_only=True)[125:].clone()
    init = x.clone()
    n = 32
    buf = torch.empty(n+1,3,64,64,device=device,dtype=x.dtype)
    z = torch.zeros(n,3,2,64,64,device=device,dtype=x.dtype)
    rng = torch.Generator(device=device).manual_seed(cfg["settings"]["seed"]+3)
    impulse = torch.zeros_like(x[0])
    impulse[0,0] = 1
    kernel = torch.stack(step.base.gradient(step.mediator(impulse)))
    a = torch.arange(64,device=device)
    a = torch.minimum(a,64-a)
    mask = torch.maximum(a[:,None],a[None,:]) <= torch.arange(1,6,device=device)[:,None,None]
    filt = torch.fft.rfft2(kernel[None]*mask[:,None])
    acc = torch.zeros(len(shifts)+1,3,64,33,device=device,dtype=torch.complex128)
    rates = torch.zeros(3,7,device=device,dtype=x.dtype)
    def block():
        buf[0].copy_(x)
        for t in range(n):
            x.copy_(step(x,z[t]))
            buf[t+1].copy_(x)
        u = (buf[1:]+buf[:-1])*.5
        w = (buf[1:]-buf[:-1])*(-1/(p.D*p.dt))
        wu = torch.fft.rfft2(w).conj()
        uh = torch.fft.rfft2(u)
        acc[-1].add_((torch.fft.rfft2(w*u).conj()*uh).sum(0))
        for j,(dy,dx) in enumerate(shifts):
            v = u*torch.roll(u,(-dy,-dx),dims=(-2,-1))
            acc[j].add_((wu*torch.fft.rfft2(v)).sum(0))
        rates[:,0].add_((step.effective_active(u)*w).sum((0,2,3)))
        proj = torch.fft.irfft2(step.base.active_ratio*wu.conj())
        rates[:,1].add_((step.base.grad_squared(u)*p.lam*proj).sum((0,2,3)))
        if p.g:
            grad = torch.fft.irfft2(uh[:,:,None,None]*filt)
            rates[:,2:].add_((grad.square().sum(3)*proj[:,:,None]).sum((0,3,4))*p.g)
    for _ in range(3):
        block()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        block()
    x.copy_(init)
    acc.zero_()
    rates.zero_()
    for j in range(100000//n):
        torch.stack([torch.randn(3,2,64,64,generator=rng,dtype=x.dtype,device=device)
                     for _ in range(n)],out=z)
        graph.replay()
        if j%1000==0:
            print(i,j,rates[:,0].mean().item()/((j+1)*n))
    m = torch.fft.irfft2(acc).cpu().numpy()/100000
    rate = rates.cpu().numpy()/100000
    local = shells(step,m)
    np.testing.assert_allclose(local.sum(1),rate[:,1],atol=1e-8)
    nl = np.diff(np.column_stack([np.zeros((3,2)),rate[:,2:],rate[:,0]-rate[:,1]]),axis=1)
    grouped = np.column_stack([local[:,:6],local[:,6:].sum(1)])
    np.testing.assert_allclose((grouped+nl).sum(1),rate[:,0],atol=1e-8)
    err = rate[:,0].mean()-reference[i,3]
    print("case",i,"error",err,"lambda",grouped.mean(0),"nl",nl.mean(0))
    np.savez(dest/f"case{i}.npz",local=local,nonlocal_bins=nl,total=rate[:,0],error=err)


if __name__ == "__main__":
    assert torch.cuda.device_count()==1
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (0,5,1,2,3,4,6,7):
            if not (dest/f"case{i}.npz").exists():
                replay(i)
