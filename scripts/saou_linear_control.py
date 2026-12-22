"""Run from repo root with OPENBLAS_NUM_THREADS=1 python -m scripts.saou_linear_control."""
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from models.saou_linear_control import LinearSAOUControl
from scripts.saou_linear_seeds import L, K, dt, rho

params = [(0.9,0,.3,.3,0),(1.2,.3,.6,0,.3),(.6,0,.3,0,.3)]
temps = [.1,.3,1.,3.,10.]
theta = np.array([[p[0]-sum(p[1:]), *p[1:]] for p in params])
phase = dt * K @ theta.T
truth = theta * (2*(K @ theta.T).T @ K)
offsets = np.arange(-4,5) % L
out = Path("dense_spectra")


def sample(seed, n, temp):
    # Condition on Fourier power and rotate X to the positive real axis.
    # conj(midpoint)*increment has real part (|Y|^2-|X|^2)/2.
    rng = np.random.default_rng(seed)
    result = np.empty((3,n,9,9))
    rotation = rho*np.exp(1j*phase)
    for start in range(0,n,256):
        shape = (min(n-start,256), L*L)
        power = rng.exponential(2*temp, shape)
        x = np.sqrt(power)
        noise = np.sqrt(temp*(1-rho**2)) * (
            1j*rng.standard_normal(shape)+rng.standard_normal(shape))
        for i in range(3):
            y = rotation[:,i]*x + noise
            z = (x+y.conj())*(y-x)/(2*temp)
            corr = np.fft.fft2(z.reshape(-1,L,L)).imag
            result[i,start:start+len(x)] = corr[:,offsets[:,None],offsets]
    return result


def run(seed):
    temp = temps[seed//20]
    train = sample(seed,16384,temp)
    test = sample(seed+1000,10000,temp)
    rates = np.empty((3,5))
    weights = {}
    for i in range(3):
        for r in range(5):
            model = LinearSAOUControl(r).fit(train[i])
            rates[i,r] = model.score(test[i]).mean()/dt
            weights[f"p{i+1}_r{r}"] = model.kernel
    np.savez(out/f"seed{seed}.npz", rates=rates, **weights)
    print(seed, rates[:,-1], flush=True)
    return rates


def plot(y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    delta = np.diff(y,axis=-1,prepend=0.)
    np.savez(out/"results.npz", rates=y, delta=delta, theory=truth, temps=temps)
    with (out/"spectra.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["P","T","size","theory_delta","rate","rate_sd","delta","delta_sd"])
        for i,t in enumerate(temps):
            for p,r in np.ndindex(3,5):
                a,b = y[i,:,p,r],delta[i,:,p,r]
                writer.writerow([p+1,t,2*r+1,truth[p,r],a.mean(),a.std(ddof=1),b.mean(),b.std(ddof=1)])
    fig,axes = plt.subplots(3,2,figsize=(11,9),layout="constrained")
    for p in range(3):
        for col,data in enumerate([y,delta]):
            ax = axes[p,col]
            x = np.arange(1,10,2)
            ax.axhline(0,color=".8",lw=.8)
            ax.plot(x,truth[p] if col else truth[p].cumsum(),"k--",label="Theory")
            for i,t in enumerate(temps):
                a = data[i,:,p]
                ax.errorbar(x+(i-2)*.16,a.mean(0),a.std(0,ddof=1),fmt="o",ms=4,
                            capsize=2,label=f"T={t:g}")
            ax.set_xticks(x)
            ax.spines[["right","top"]].set_visible(False)
            if not col:
                ax.set_ylabel(f"P{p+1}    EPR")
            if p==2:
                ax.set_xlabel("Kernel side length")
    axes[0,0].set_title("Test EPR")
    axes[0,1].set_title("Paired EPR increment")
    fig.suptitle("SAOU   /   Dense rotational force     |     Mean and SD over 20 seeds")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=6)
    for ext in ["png","pdf"]:
        fig.savefig(out/f"spectra.{ext}",dpi=160)


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    with Pool(8) as pool:
        plot(np.array(pool.map(run,range(100),chunksize=1)).reshape(5,20,3,5))
