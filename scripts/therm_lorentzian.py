"""Lorentzian AMB sweep from KNEEP burned states. Run from the CNEEP_v2 root."""
import csv
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
import models
from models.therm_force_amb import ThermForceNEEP

root = Path("../therm_lam1")
models.__path__.append(str(Path("../KNEEP/models").resolve()))
from models.lorentzian import LorentzianStepper, Physics

cfg = json.loads((root/"run.json").read_text())
out = root/"cnn"
settings = dict(width=64, depth=3, steps=3000, batch=8, train_frames=256,
                validation_pairs=1024, test_steps=2048, seed=3, lr=.001,
                min_lr=.00001, alpha=-.5, clip=1., validate_every=100)


def generate(i):
    torch.set_num_threads(1)
    p = Physics(**cfg["conditions"][i])
    step = LorentzianStepper(p,lramb_root=str(Path("../LRAMB").resolve()))
    field = torch.load(root/f"{i:03}.pt",map_location="cpu",weights_only=True)
    assert field.shape == (128,64,64) and p.lam == -1 and p.dt == .01
    torch.manual_seed(30000+i)
    for split,x,n in [("train",field[:100],256),("valid",field[100:125],48),
                      ("test",field[125:],2048)]:
        video = torch.empty(n+1,*x.shape,dtype=torch.float32)
        video[0] = x
        ref = []
        for j in range(n):
            y = step(x,torch.randn(len(x),2,64,64,dtype=x.dtype))
            if split == "test":
                ref.append((-(step.effective_active((x+y)/2)*(y-x)).sum((-1,-2))/(p.D*p.dt)))
            video[j+1] = y
            x = y
        assert torch.isfinite(video).all()
        torch.save(video,out/f"{i}_{split}.pt")
    np.save(out/f"{i}_ref.npy",torch.stack(ref).numpy())
    print("generated",i,flush=True)


def fit(job):
    i,r = job
    torch.set_num_threads(1)
    path = out/f"{i}_{r}"
    if path.with_suffix(".npy").exists():
        return
    def load(split):
        return torch.load(out/f"{i}_{split}.pt",weights_only=True,mmap=True)
    train,valid,test = map(load,["train","valid","test"])
    std,mean = torch.std_mean(train)
    torch.manual_seed(3)
    net = ThermForceNEEP(r,width=64).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(),lr=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,3000,eta_min=1e-5)
    rng = torch.Generator().manual_seed(3)
    def pair(v,k):
        t,m = k//v.size(1),k%v.size(1)
        return (torch.stack([v[t,m],v[t+1,m]],1)-mean)/std
    @torch.no_grad()
    def evaluate(v,indices):
        return torch.cat([net(pair(v,k)) for k in indices.split(8)])
    best = float("inf")
    history = []
    for j in range(1,3001):
        k = torch.randint(25600,(8,),generator=rng)
        opt.zero_grad()
        loss = net.loss(pair(train,k))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if j%100 == 0:
            val = (4*torch.expm1(-.5*evaluate(valid,torch.arange(1024)))).mean().item()
            history.append([j,val])
            np.savetxt(path.with_suffix(".csv"),history,delimiter=",")
            if val < best:
                best = val
                torch.save(dict(model=net.state_dict(),step=j,mean=mean,std=std),path.with_suffix(".pt"))
    state = torch.load(path.with_suffix(".pt"),weights_only=True)
    net.load_state_dict(state["model"])
    rates = evaluate(test,torch.arange(6144)).reshape(-1,3).numpy()/.01
    np.save(path.with_suffix(".npy"),rates)
    print("fit",i,r,state["step"],rates.mean(),flush=True)


def plot(out=out, label="CPU pilot", count=11):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = np.loadtxt(root/"epr_recovery_vs_g.csv",delimiter=",",skiprows=1)
    ref = ref[:count]
    g = ref[:,0]
    rates = np.array([[np.load(out/f"{i}_{r}.npy").mean(0) for r in range(6)] for i in range(count)])
    delta = np.diff(rates,axis=1,prepend=0.)
    active = np.array([np.load(out/f"{i}_ref.npy").mean() for i in range(count)])
    with (out/"summary.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["g","R","EPR","increment","increment_sem","test_active","KNEEP","KNEEP_active"])
        for i,r in np.ndindex(count,6):
            d = delta[i,r]
            w.writerow([g[i],r,rates[i,r].mean(),d.mean(),d.std(ddof=1)/np.sqrt(3),active[i],*ref[i,[4,3]]])
    fig,ax = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    ax[0].plot(g,ref[:,3],"k--",label="Original active")
    ax[0].plot(g,ref[:,4],"k:",label="KNEEP")
    ax[0].plot(g,active,"x",label="New test active")
    for r in range(6):
        ax[0].plot(g,rates[:,r].mean(1),".-",label=f"R={r}")
    ax[0].legend(ncol=2,fontsize=8)
    ax[0].set(xlabel="g",ylabel="Test EPR")
    im=ax[1].imshow(delta.mean(2),aspect="auto",cmap="coolwarm",vmin=-abs(delta.mean(2)).max(),vmax=abs(delta.mean(2)).max())
    ax[1].set(yticks=range(count),yticklabels=[f"{x:.3f}" for x in g],xlabel="Radius",ylabel="g",title="Paired EPR increments")
    fig.colorbar(im,ax=ax[1])
    fig.suptitle("ThermForceNEEP | Lorentzian AMB | lambda = -1, ell = 8, D = 0.01 | "+label)
    for ext in ("png","pdf"):
        fig.savefig(out/f"spectra.{ext}",dpi=160)


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    (out/"settings.json").write_text(json.dumps(settings,indent=2))
    order = [0,5,10,1,2,3,4,6,7,8,9]
    with Pool(4) as pool:
        pool.map(generate,[i for i in order if not (out/f"{i}_ref.npy").exists()])
    with Pool(12) as pool:
        pool.map(fit,[(i,r) for i in order for r in range(6)],chunksize=1)
    plot()
