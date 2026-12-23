"""Single visible GPU. Regenerate one condition at a time from KNEEP burn-in."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from scripts.therm_lorentzian import (root, cfg, Physics, LorentzianStepper,
                                      ThermForceNEEP, plot)

out = root/"gpu64"
s = cfg["settings"]
device = "cuda:0"


@torch.no_grad()
def simulate(i):
    p = Physics(**cfg["conditions"][i])
    step = LorentzianStepper(p,device=device,lramb_root=str(Path("../LRAMB").resolve()))
    x = torch.load(root/f"{i:03}.pt",map_location=device,weights_only=True)
    assert x.shape == (128,64,64) and p.lam == -1 and p.dt == .01
    torch.manual_seed(30000+i)
    videos = []
    for name,state,n in [("train",x[:100],10000),("valid",x[100:125],10000),
                         ("test",x[125:],100000)]:
        video = torch.empty(n+1,*state.shape,dtype=torch.float32,device=device)
        video[0] = state
        if name == "test":
            ref = torch.empty(n,3,dtype=torch.float64,device=device)
        for j in range(n):
            y = step(state,torch.randn(len(state),2,64,64,dtype=state.dtype,device=device))
            if name == "test":
                ref[j] = -(step.effective_active((state+y)/2)*(y-state)).sum((-1,-2))/(p.D*p.dt)
            video[j+1] = y
            state = y
            if (j+1)%10000 == 0 or j==99:
                print(i,name,j+1,state.std().item())
        assert torch.isfinite(state).all()
        videos.append(video)
    np.save(out/f"{i}_ref.npy",ref.cpu().numpy())
    return videos


def train_radius(i,r,videos):
    train,valid,test = videos
    torch.manual_seed(s["fit_seed"])
    net = ThermForceNEEP(r,width=s["width"],depth=s["depth"]).to(device,memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(),lr=s["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,s["iterations"],eta_min=s["min_lr"])
    std,mean = torch.std_mean(train)
    rng = torch.Generator(device=device).manual_seed(s["fit_seed"])
    path = out/f"{i}_{r}"
    def pairs(v,k):
        flat = v.flatten(0,1)
        return (torch.stack([flat[k],flat[k+v.size(1)]],1)-mean)/std
    @torch.no_grad()
    def evaluate(v,idx):
        return torch.cat([net(pairs(v,k)) for k in idx.split(256)])
    val_idx = torch.randperm(250000,device=device,generator=rng)[:8192]
    best = float("inf")
    start = time.monotonic()
    with path.with_suffix(".csv").open("w") as hist:
        for j in range(1,s["iterations"]+1):
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(1000000,(s["batch_size"],),device=device,generator=rng)
            for k in idx.split(256):
                (net.loss(pairs(train,k))*(len(k)/len(idx))).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),s["clip_norm"])
            opt.step()
            sched.step()
            if j==1 or j%s["validate_every"]==0:
                val = (4*torch.expm1(-.5*evaluate(valid,val_idx))).mean().item()
                if not np.isfinite(val):
                    raise ValueError((i,r,j,val))
                if val < best:
                    best = val
                    torch.save(dict(model=net.state_dict(),mean=mean,std=std,step=j,val=val),path.with_suffix(".pt"))
                print(i,r,j,val,round(time.monotonic()-start,1),sep=",",file=hist,flush=True)
                if j in (1,100) or j%1000==0:
                    print("fit",i,r,j,val,best,round(time.monotonic()-start,1))
    ck = torch.load(path.with_suffix(".pt"),weights_only=True)
    net.load_state_dict(ck["model"])
    rates = evaluate(test,torch.arange(300000,device=device)).reshape(-1,3).cpu().numpy()/.01
    np.save(path.with_suffix(".npy"),rates)
    print("complete",i,r,ck["step"],rates.mean())


if __name__ == "__main__":
    assert torch.cuda.device_count()==1
    print(torch.cuda.get_device_properties(0))
    out.mkdir(exist_ok=True)
    (out/"config.json").write_text(json.dumps(dict(reference=cfg,active_g=[k/1000 for k in range(8)],validation_subset=8192,
        microbatch=256,simulation_seed_base=30000,model="ThermForceNEEP"),indent=2))
    for i in [5,0,1,2,3,4,6,7]:
        pending = [r for r in [2,1,0,3,4,5] if not (out/f"{i}_{r}.npy").exists()]
        if pending:
            videos = simulate(i)
            for r in pending:
                train_radius(i,r,videos)
            del videos
            torch.cuda.empty_cache()
    plot(out,"L40S",count=8)
