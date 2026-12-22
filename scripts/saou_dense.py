"""CPU sweep: python -m scripts.saou_dense --workers 10"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
from models.therm_force_neep import ThermForceNEEP
from scripts.saou_linear_seeds import L, dt, rho, K

params = [(0.9,0,.3,.3,0),(1.2,.3,.6,0,.3),(.6,0,.3,0,.3)]
theta = np.array([[p[0]-sum(p[1:]), *p[1:]] for p in params])
truth = theta * (2*(K @ theta.T).T @ K)


def sample(n, p, seed, temp):
    # Exact stationary complex OU pairs; standardize both frames by sqrt(T).
    rng = torch.Generator().manual_seed(seed)
    def noise():
        return torch.randn(n,L,L,2,generator=rng)*temp**0.5
    x = torch.view_as_complex(noise())
    phase = torch.tensor(dt*K@theta[p],dtype=torch.float32).reshape(L,L)
    y = rho*torch.fft.ifft2(torch.fft.fft2(x)*torch.exp(1j*phase))
    y += (1-rho**2)**0.5*torch.view_as_complex(noise())
    return torch.view_as_real(torch.stack([x,y],1)).movedim(-1,2)/temp**0.5


def fit(job):
    args,p,r,seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = ThermForceNEEP(r,width=args.width).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    valid = sample(512,p,seed+100000,args.temp)
    best = float("inf")
    path = args.out/f"p{p+1}_r{r}_s{seed}.pt"
    for i in range(args.steps):
        pair = sample(args.batch,p,seed*1000000+i,args.temp)
        opt.zero_grad()
        model.loss(pair).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (i+1)%50 == 0 or i+1 == args.steps:
            with torch.no_grad():
                val = torch.stack([model.loss(x) for x in valid.split(32)]).mean().item()
                if val < best:
                    best = val
                    torch.save(dict(state=model.state_dict(),step=i+1,val=val),path)
    ckpt = torch.load(path,weights_only=True)
    model.load_state_dict(ckpt["state"])
    with torch.no_grad():
        test = sample(10000,p,seed+200000,args.temp)
        score = torch.cat([model(x) for x in test.split(32)]).numpy()/dt
    print(p+1,r,seed,ckpt["step"],score.mean(),flush=True)
    return score


def main():
    parser = argparse.ArgumentParser()
    for key,value in dict(workers=10,steps=300,batch=32,width=64,seeds=1).items():
        parser.add_argument("--"+key,type=int,default=value)
    parser.add_argument("--temp",type=float,default=1.)
    parser.add_argument("--out",type=Path,default=Path("cnn_spectra"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    (args.out/"settings.txt").write_text(str(args))
    jobs = [(args,p,r,s+5) for s in range(args.seeds) for p in range(3) for r in range(5)]
    with Pool(args.workers) as pool:
        rates = np.array(pool.map(fit,jobs,chunksize=1)).reshape(-1,3,5,10000)
    delta = np.diff(rates,axis=2,prepend=0.)
    np.savez(args.out/"scores.npz",rates=rates,truth=truth)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(3,2,figsize=(10,8),layout="constrained")
    rows = []
    for p in range(3):
        for col,data in enumerate([rates,delta]):
            a = data[:,p].mean(0)
            x = np.arange(1,10,2)
            ax = axes[p,col]
            ax.plot(x,truth[p] if col else truth[p].cumsum(),"k--o",label="Theory")
            ax.errorbar(x,a.mean(1),a.std(1,ddof=1)/100,fmt="o-",capsize=4,label="CNN")
            ax.set_xticks(x)
            ax.axhline(0,color=".8",lw=.8)
            if not col:
                ax.set_ylabel(f"P{p+1}    EPR")
            if p==2:
                ax.set_xlabel("Kernel side length")
        for r in range(5):
            rows.append([p+1,2*r+1,truth[p,r],rates[:,p,r].mean(),a[r].mean(),a[r].std(ddof=1)/100])
    np.savetxt(args.out/"spectra.csv",rows,delimiter=",",fmt="%.6g",
               header="P,size,theory_delta,rate,delta,paired_test_se",comments="")
    axes[0,0].set_title("Test EPR")
    axes[0,1].set_title("Paired EPR increment")
    axes[0,0].legend()
    fig.suptitle(f"SAOU   /   ThermForceNEEP     T={args.temp:g}     {args.seeds} seed(s)     test SE only")
    for ext in ["png","pdf"]:
        fig.savefig(args.out/f"spectra.{ext}",dpi=160)


if __name__ == "__main__":
    main()
