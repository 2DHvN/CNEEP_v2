"""Replay exact GPU test noise and assign each gradient product to max(R,S)."""
import numpy as np
import torch
from scripts.therm_lorentzian_gpu import Physics, LorentzianStepper, Path, root, cfg, out, device

dest = root/"outer"
dest.mkdir(exist_ok=True)


@torch.no_grad()
def replay(i):
    p = Physics(**cfg["conditions"][i])
    step = LorentzianStepper(p,device=device,lramb_root=str(Path("../LRAMB").resolve()))
    x = torch.load(root/f"{i:03}.pt",map_location=device,weights_only=True)[125:].clone()
    def noise(n):
        return torch.randn(n,2,64,64,dtype=x.dtype,device=device)
    torch.manual_seed(30000+i)
    for n in [100,25]:
        for _ in range(10000):
            noise(n)
    initial = x.clone()
    z = torch.empty(16,3,2,64,64,device=device,dtype=x.dtype)
    frames = torch.empty(17,3,64,64,device=device,dtype=x.dtype)
    def block():
        frames[0].copy_(x)
        for j in range(16):
            x.copy_(step(x,z[j]))
            frames[j+1].copy_(x)
    z.zero_()
    for _ in range(3):
        block()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        block()
    x.copy_(initial)
    impulse = torch.zeros_like(x[0])
    impulse[0,0] = 1
    kernel = torch.stack(step.base.gradient(step.mediator(impulse)))
    a = torch.arange(64,device=device)
    a = torch.minimum(a,64-a)
    radii = torch.maximum(a[:,None],a[None,:])
    mask = radii <= torch.arange(1,6,device=device)[:,None,None]
    filters = torch.fft.rfft2(kernel[None]*mask[:,None])
    data = torch.empty(100000,3,7,device=device,dtype=x.dtype)
    for j in range(0,100000,16):
        torch.stack([noise(3) for _ in range(16)],out=z)
        graph.replay()
        mid = ((frames[1:]+frames[:-1])*.5).flatten(0,1)
        dx = (frames[1:]-frames[:-1]).flatten(0,1)
        w = torch.fft.irfft2(step.base.active_ratio*torch.fft.rfft2(dx))*(-1/(p.D*p.dt))
        local = (w*p.lam*step.base.grad_squared(mid)).sum((-2,-1))
        grad = torch.fft.irfft2(torch.fft.rfft2(mid)[:,None,None]*filters)
        cum = (grad.square().sum(2)*w[:,None]).sum((-2,-1))*p.g
        direct = -(step.effective_active(mid)*dx).sum((-1,-2))/(p.D*p.dt)
        data[j:j+16] = torch.cat([local[:,None],cum,direct[:,None]],1).view(16,3,7)
        if j%20000==0:
            print(i,j,direct.mean().item())
    v = data.cpu().numpy()
    saved = np.load(out/f"{i}_ref.npy")
    err = np.max(abs(saved-v[:,:,6]))
    print("max error",i,err)
    np.testing.assert_allclose(saved,v[:,:,6],rtol=1e-7,atol=1e-6)
    means = v.mean(0)
    means[:,1:6] += means[:,0:1]
    print(i,means.mean(0))
    np.save(dest/f"ref{i}.npy",means)


if __name__ == "__main__":
    assert torch.cuda.device_count()==1
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (5,1,2,0):
            if not (dest/f"ref{i}.npy").exists():
                replay(i)
