"""Sparse SAOU spectra. Run from scripts with saou_linear_seeds available."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import saou_linear_seeds as s

out = Path("sparse_spectra")
out.mkdir(exist_ok=True)
patterns = ["1000", "0100", "0010", "0001", "1010", "0101"]
cases = [(b, p) for b in (0., .2) for p in patterns]
theta = np.array([[b, *map(int, p)] for b, p in cases])
mu = 2 * s.rho * np.sin(s.dt * s.K @ theta.T)
bases = [np.eye(5), s.relative]
gt = np.array([[(np.linalg.solve(B, t) * (2*(s.K @ t) @ s.K @ B)) for B in bases] for t in theta])


def draw(seed, batches):
    # Same initial power and innovations for all parameter settings.
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(batches):
        power = rng.exponential(2, (512, s.L**2))
        noise = np.sqrt(power * (1-s.rho**2)) * rng.standard_normal(power.shape)
        drift = power @ (mu[:, :, None]*s.K[:, None, :]).reshape(s.L**2, -1)
        parts.append(drift.reshape(512, len(cases), 5)/2 + (noise @ s.K)[:, None, :])
    return np.concatenate(parts)


rows = []
for seed in range(20):
    train = draw(seed, 32)
    test = draw(1000+seed, 2).mean(0)/s.dt
    pair = []
    for i in range(len(cases)):
        s.test = test[i]
        absolute, _ = s.fit(train[:, i], bases[0])
        rel, regroup = s.fit(train[:, i], bases[1])
        np.testing.assert_allclose(absolute, regroup, atol=1e-4)
        pair.append([absolute, rel])
    rows.append(pair)
y = np.array(rows)
with (out/'seeds.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['omega0','a1','a2','a3','a4','basis','k','GT','mean','sd',*[f'seed{i}' for i in range(20)]])
    for i, t in enumerate(theta):
        for j, label in enumerate(['absolute','relative']):
            for k, values in enumerate(y[:, i, j].T):
                writer.writerow([t.sum(), *t[1:], label, k, gt[i,j,k], values.mean(), values.std(ddof=1), *values])
        print(t.sum(), cases[i], 'relative', y[:,i,1].mean(0).round(2), y[:,i,1].std(0,ddof=1).round(2))

for page, b in enumerate((0., .2)):
    fig, axes = plt.subplots(3, 2, figsize=(11,10))
    fig.subplots_adjust(left=.09,right=.98,bottom=.08,top=.85,hspace=.48,wspace=.19)
    fig.text(.07,.95, f'Sparse SAOU spectra   /   b = {b:g}', fontsize=21, weight='bold', color='#182c40')
    fig.text(.07,.916, 'Parameters in each panel are (ω₀, a₁, a₂, a₃, a₄).   Faint dots show 20 paired seeds.   Bars show ±1 SD.',fontsize=11)
    for m, ax in enumerate(axes.flat):
        i = page*6+m
        ax.set_title('(' + ', '.join(f'{v:g}' for v in [theta[i].sum(), *theta[i,1:]]) + ')',loc='left',weight='bold')
        ax.axhline(0,color='#8997a3',lw=.9)
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_xticks(range(5))
        ax.set_xlim(-.5,4.5)
        for j,(color,label) in enumerate([('#006baf','Absolute'),('#cc4823','Relative')]):
            v = y[:,i,j]
            x = np.arange(5)+(j-.5)*.32
            ax.scatter((x+np.linspace(-.085,.085,20)[:,None]).ravel(),v.ravel(),s=11,color=color,alpha=.27,edgecolors='none')
            ax.errorbar(x,v.mean(0),yerr=v.std(0,ddof=1),fmt='o',ms=5,capsize=3,color=color,label=label+' mean',zorder=4)
            ax.scatter(x,gt[i,j],marker='_',s=185,color='#111827',lw=2,zorder=5,label='Theory' if j==0 else None)
        if m%2==0: ax.set_ylabel('EP rate')
        if m>=4: ax.set_xlabel('Shell k')
    h,l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper left',bbox_to_anchor=(.06,.907),ncol=3,frameon=False)
    for ext in ('png','pdf'):
        fig.savefig(out/f'spectra_{page}.{ext}',dpi=165)
    fig.savefig(out/f'check_{page}.png',dpi=52)
    plt.close(fig)

