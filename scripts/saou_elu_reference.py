"""Evaluate known relative forces on the ELU test realizations and summarize fits."""
import sys
import csv
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from scripts import saou_temperature as exp
from scripts import plot_saou_temperature as plot
from models.saou import exact_epr_increments, theoretical_epr_gram

out = Path(sys.argv[2])
config = exp.ExperimentConfig()
ti = config.temperatures.index(1.)
torch.set_num_threads(2)
plt = plot._pyplot(out)
fig, axes = plt.subplots(1,3,figsize=(16,4.7), layout="constrained")
rows = []
for i,ax in enumerate(axes):
    cfg = exp._condition_saou(config,i,ti)
    seed = exp._data_seeds(config,i,ti)[1]
    device = torch.device('cuda',int(i==1))
    torch.cuda.set_device(device)
    cache = out/f"test_{seed}.npy"
    if not cache.exists():
        video = exp.simulate_trajectories(cfg,1,config.test_samples,config.burn_steps,seed,device,torch.float32)
        def ep(c):
            return exact_epr_increments(video,c,256,device).mean()
        v = [cfg.omega0,*cfg.amplitudes]
        ref = []
        for k in range(5):
            a = [val if k==j else 0. for j,val in enumerate(v)]
            ref.append(ep(replace(cfg,omega0=a[0],amplitudes=tuple(a[1:]))))
        np.testing.assert_allclose(sum(ref),ep(cfg),atol=1.e-9)
        np.save(cache,ref)
    ref = np.load(cache)
    theory = theoretical_epr_gram(cfg).sum(1)*cfg.dt
    print(i+1, "theory",theory,"trajectory",ref,flush=True)
    path = out/f"p{i+1}.csv"
    if not path.exists():
        continue
    data = np.loadtxt(path,delimiter=",",ndmin=2)
    if len(data)!=config.repeats:
        continue
    assert set(data[:,0])==set(range(5,10))
    pred = data[:,2:]
    x = np.arange(5)
    ax.bar(x-.18,pred.mean(0),.36,color='steelblue',alpha=.82,yerr=pred.std(0,ddof=1),capsize=3,label='ELU')
    ax.bar(x+.18,theory,.36,color='mediumseagreen',alpha=.82,label='Theory')
    ax.scatter(x+.18,ref,color='black',marker='_',s=190,lw=2,label='Exact on test',zorder=5)
    ax.axhline(0,color='k',lw=.7)
    ax.set_xticks(x,plot.KERNEL_LABELS)
    ax.set_xlabel('Kernel $k$')
    ax.set_title(f'$P_{i+1}$,  $T=1$')
    plot._style_axis(ax)
    if i==0:
        ax.set_ylabel(r'$\langle\Delta S_k\rangle$')
        ax.legend(frameon=False,fontsize=11)
    for k in range(6):
        val = pred[:,k] if k<5 else pred.sum(1)
        rows.append([i+1,k if k<5 else 'total',np.r_[theory,theory.sum()][k],np.r_[ref,ref.sum()][k],
                     val.mean(),val.std(ddof=1),*val])
if len(rows)==18:
    with (out/'comparison.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['P','k','theory','exact_test','mean','sd',*[f'seed{s}' for s in range(5,10)]])
        w.writerows(rows)
    for ext in ('png','pdf'):
        fig.savefig(out/f'comparison.{ext}',dpi=160)
    fig.savefig(out/'preview.png',dpi=70)

