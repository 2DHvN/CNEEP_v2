"""Matched 3000-step sweep with a wider 9x9 control."""
from argparse import Namespace
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scripts.saou_dense import fit, truth


if __name__ == "__main__":
    out = Path("duration3000")
    out.mkdir()
    jobs = []
    for w in [128,64]:
        args = Namespace(width=w, steps=3000, batch=32, temp=1., out=out/str(w))
        args.out.mkdir()
        for r in ([4] if w==128 else range(4,-1,-1)):
            for p in range(3):
                jobs.append((args,p,r,5))
    with Pool(18) as pool:
        scores = np.array(pool.map(fit,jobs,chunksize=1)).reshape(6,3,-1)[::-1].transpose(1,0,2)
    base = np.load("cnn_spectra/scores.npz")["rates"][0]
    np.savez(out/"scores.npz",long=scores,short=base,truth=truth)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(3,2,figsize=(10,9),layout="constrained")
    rows = []
    x = np.arange(1,10,2)
    for p in range(3):
        a,b = base[p],scores[p]
        for col,ax in enumerate(axes[p]):
            ax.axhline(0,color=".8",lw=.8)
            ax.plot(x,truth[p] if col else truth[p].cumsum(),"k--",label="Theory")
            for data,label in [(a,"64 / 300"),(b[:5],"64 / 3000")]:
                q = np.diff(data,axis=0,prepend=0.) if col else data
                ax.errorbar(x,q.mean(1),q.std(1)/100,fmt="o-",capsize=3,label=label)
            if not col:
                ax.errorbar(9,b[5].mean(),b[5].std()/100,fmt="D",color="purple",label="128 / 3000")
                ax.set_ylabel(f"P{p+1}    EPR")
            ax.set_xticks(x)
            if p==2:
                ax.set_xlabel("Kernel side length")
        for r in range(5):
            rows.append([p+1,x[r],truth[p,:r+1].sum(),a[r].mean(),b[r].mean(),q[r].mean(),b[5].mean() if r==4 else np.nan])
    axes[0,0].set_title("Test EPR")
    axes[0,1].set_title("Paired increment (64 channels)")
    fig.suptitle("SAOU   /   T = 1     |     channels / steps     |     seed 5, test SE only")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=4)
    np.savetxt(out/"comparison.csv",rows,fmt="%.5g",delimiter=",",header="P,size,theory,short64,long64,delta64,long128",comments="")
    for ext in ("png","pdf"):
        fig.savefig(out/f"comparison.{ext}",dpi=160)
