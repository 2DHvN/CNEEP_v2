"""Matched-trajectory lambda-stencil diagnostics. One visible L40S.
Use the same GPU noise sequence and CUDA graph as therm_outer.
"""
from itertools import product
import numpy as np
import torch
from scripts.therm_lorentzian_gpu import Physics, LorentzianStepper, Path, root, cfg, out, device

dest = root/"stencils"
dest.mkdir(exist_ok=True)
names = ["ISO","Sobel","Scharr","D2","D4","D6","D8"]


def gradients(n):
    from lramb.stencils import DX,D8
    def smoothed(w):
        return np.outer(w,[-.5,0,.5])
    kernels = [DX,smoothed([.25,.5,.25]),smoothed([3/16,10/16,3/16]),
               np.array([[-.5,0,.5]]),np.array([[1/12,-2/3,0,2/3,-1/12]]),
               np.array([[-1/60,3/20,-3/4,0,3/4,-3/20,1/60]]),D8[None]]
    g = np.zeros((len(kernels),n,n))
    for i,k in enumerate(kernels):
        h,w = k.shape
        g[i,:h,:w] = k
        g[i] = np.roll(g[i],(-(h//2),-(w//2)),axis=(0,1))
    np.testing.assert_allclose((g*(np.fft.fftfreq(n)*n)).sum((1,2)),1.)
    return np.stack([g,g.transpose(0,2,1)],1)


def matrices(k,ratio):
    # K_ab = sum_z P(z) G(a-z).G(b-z), for output at x, inputs at x+a,x+b.
    # P is even. Include all z, including centers beyond the retained window.
    offsets = list(product(range(-2,3),repeat=2))
    p = np.fft.irfft2(ratio)
    shifted = np.stack([np.roll(k,(a,b),axis=(-2,-1)) for a,b in offsets],2)
    t = shifted.reshape(len(names),2,25,-1)
    Q = ((t*p.ravel())@t.swapaxes(-2,-1)).sum(1)
    local = shifted[:,:,:,0,0]
    bare = (local.swapaxes(1,2)@local)
    mat = []
    for radius in (1,2):
        keep = np.max(np.abs(offsets),axis=1)<=radius
        mask = keep[:,None]*keep[None,:]
        mat.extend([Q*mask,bare*mask])
    return np.stack(mat),offsets


@torch.no_grad()
def run(i):
    p = Physics(**cfg["conditions"][i])
    assert p.dx == 1 and p.n == 64
    step = LorentzianStepper(p,device=device,lramb_root=str(Path("../LRAMB").resolve()))
    x = torch.load(root/f"{i:03}.pt",map_location=device,weights_only=True)[125:].clone()
    k = gradients(p.n)
    ratio = step.base.active_ratio
    mats,offsets = matrices(k,ratio.cpu().numpy())
    mat = torch.as_tensor(mats,device=device).flatten(-2)
    filters = torch.fft.rfft2(torch.as_tensor(k,device=device)).conj()
    def noise(n):
        return torch.randn(n,2,64,64,dtype=x.dtype,device=device)
    torch.manual_seed(30000+i)
    for n in [100,25]:
        for _ in range(10000):
            noise(n)
    initial = x.clone()
    z = torch.zeros(16,3,2,64,64,device=device,dtype=x.dtype)
    frames = torch.empty(17,3,64,64,device=device,dtype=x.dtype)
    def block():
        frames[0].copy_(x)
        for j in range(16):
            x.copy_(step(x,z[j]))
            frames[j+1].copy_(x)
    for _ in range(3):
        block()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        block()
    x.copy_(initial)
    buf = torch.empty(65,3,64,64,device=device,dtype=x.dtype)
    def diagnostic(v):
        mid = ((v[1:]+v[:-1])*.5).flatten(0,1)
        delta = (v[1:]-v[:-1]).flatten(0,1)
        w = delta*(-1/(p.D*p.dt))
        proj = torch.fft.irfft2(ratio*torch.fft.rfft2(w))
        direct = (step.effective_active(mid)*w).sum((-2,-1))
        nonlocal_ep = (step.nonlocal_active(mid)*proj).sum((-2,-1))
        grad = torch.fft.irfft2(torch.fft.rfft2(mid)[:,None,None]*filters)
        sq = grad.square().sum(2)*p.lam
        full = (sq*proj[:,None]).sum((-2,-1))
        uncorrected = (sq*w[:,None]).sum((-2,-1))
        # S_ab = sum_x dphi(x) phi(x+a) phi(x+b); anchor differences at x.
        u = torch.stack([torch.roll(mid,(-a,-b),dims=(-2,-1)) for a,b in offsets],1).flatten(2)
        def contract(vv,weight):
            S = torch.bmm(vv*weight.flatten(1)[:,None],vv.transpose(1,2))
            return S.flatten(1) @ mat[::2].flatten(0,1).T * p.lam
        raw = contract(u,w)
        anchored = contract(u-u[:,12:13],w)
        S = torch.bmm(u*proj.flatten(1)[:,None],u.transpose(1,2))
        factored = S.flatten(1) @ mat[1::2].flatten(0,1).T * p.lam
        return torch.cat((direct[:,None],nonlocal_ep[:,None],full,uncorrected,
                          anchored,raw,factored),1).reshape(-1,3,2+8*len(names))
    # Validate a truncated effective kernel independently by direct impulse convolution.
    test = initial[0]
    for R in [1,2]:
        patch = torch.zeros_like(test)
        for a,b in offsets:
            if max(abs(a),abs(b))<=R:
                patch[a,b] = test[a,b]-test[0,0]
        vec = torch.stack([patch[a,b] for a,b in offsets])
        exact = torch.fft.irfft2(ratio*torch.fft.rfft2(
            torch.fft.irfft2(torch.fft.rfft2(patch)*filters).square().sum(1)))[:,0,0]
        torch.testing.assert_close(mat[2*R-2]@torch.outer(vec,vec).flatten(),exact,atol=1e-12,rtol=1e-10)
    vals = []
    for j in range(0,100000,64):
        n = min(64,100000-j)
        buf[0].copy_(x)
        for start in range(0,n,16):
            torch.stack([noise(3) for _ in range(16)],out=z)
            graph.replay()
            buf[start+1:start+17].copy_(frames[1:])
        vals.append(diagnostic(buf[:n+1]))
        if j%20000==0:
            print(i,j,vals[-1][:,:,0].mean().item())
    v = torch.cat(vals).cpu().numpy()
    saved = np.load(out/f"{i}_ref.npy")
    err = np.max(abs(saved-v[:,:,0]))
    np.testing.assert_allclose(saved,v[:,:,0],rtol=1e-7,atol=1e-6)
    np.testing.assert_allclose(v[:,:,0],v[:,:,1]+v[:,:,2],rtol=1e-9,atol=1e-9)
    t = v[:,:,2:].reshape(100000,3,8,len(names))
    np.testing.assert_allclose(t[:,:,6,0],t[:,:,0,0],rtol=1e-9,atol=1e-9)
    print("verified",i,err,t.mean((0,1))[:,0],t.mean((0,1))[0])
    np.savez(dest/f"case{i}.npz",names=names,g=p.g,error=err,ref=v[:,:,0],nl=v[:,:,1],
             local=t[:,:,0],uncorrected=t[:,:,1],anchored=t[:,:,2:4],raw=t[:,:,4:6],factored=t[:,:,6:8])


if __name__ == "__main__":
    assert torch.cuda.device_count()==1
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (0,5,1,2):
            if not (dest/f"case{i}.npz").exists():
                run(i)
