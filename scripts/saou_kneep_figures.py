"""Linear paired controls for KNEEP's SAOU temperature figures."""
import csv
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import saou_linear_seeds as s

sys.path.insert(0, str(Path(sys.argv[1]).resolve() / "scripts"))
import plot_saou_temperature as plot

out = Path("kneep_linear")
out.mkdir(exist_ok=True)
params = [(0.9,0,.3,.3,0),(1.2,.3,.6,0,.3),(.6,0,.3,0,.3)]
temps = [.1,.3,1.,3.,10.]
cfg = SimpleNamespace(parameters=[SimpleNamespace(omega0=p[0],amplitudes=p[1:]) for p in params],
                      temperatures=temps, dt=s.dt)
bases = [np.eye(5), s.relative]
theta = np.array([[p[0]-sum(p[1:]), *p[1:]] for p in params])
mu = 2*s.rho*np.sin(s.dt*s.K@theta.T)
gt = np.array([[np.linalg.solve(B,t)*(2*(s.K@t)@s.K@B) for B in bases] for t in theta])


def sample(seed, n, T):
    rng = np.random.default_rng(seed)
    parts = []
    for start in range(0,n,512):
        power = rng.exponential(2*T, (min(512,n-start),s.L**2))
        noise = np.sqrt(power*T*(1-s.rho**2))*rng.standard_normal(power.shape)
        drift = power @ (mu[:,:,None]*s.K[:,None,:]).reshape(s.L**2,-1)
        parts.append((drift.reshape(len(power),3,5)/2+(noise@s.K)[:,None,:])/T)
    return np.concatenate(parts)


y = np.empty((5,20,3,2,5))
for ti,T in enumerate(temps):
    for seed in range(20):
        idx = 20*ti+seed
        train = sample(idx,16384,T)
        test = sample(idx+1000,10000,T).mean(0)/s.dt
        for i in range(3):
            s.test = test[i]
            a,_ = s.fit(train[:,i],bases[0])
            r,g = s.fit(train[:,i],bases[1])
            np.testing.assert_allclose(a,g,atol=1e-4)
            y[ti,seed,i] = [a,r]
    print('completed',T,flush=True)

plt = plot._pyplot(out)
with (out/'increments.csv').open('w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['basis','P','T','kernel','theory','mean','sd',*[f'rep{j}' for j in range(20)]])
    for j,name in enumerate(['absolute','relative']):
        summary, kernels = [], []
        for ti,T in enumerate(temps):
            for i in range(3):
                for k in range(6):
                    v = y[ti,:,i,j,k] if k<5 else y[ti,:,i,j].sum(1)
                    truth = gt[i,j,k] if k<5 else gt[i,j].sum()
                    row = dict(parameter_index=i+1,temperature_index=ti+1,temperature=T,kernel_index=k,
                               predicted_epr_mean=v.mean(),predicted_epr_std=v.std(ddof=1),theoretical_epr_rate=truth)
                    (kernels if k<5 else summary).append(row)
                    writer.writerow([name,i+1,T,k if k<5 else 'total',*(s.dt*np.r_[truth,v.mean(),v.std(ddof=1),v])])
        plot._make_figures(cfg,summary,kernels,out,out/name,200)

from matplotlib.backends.backend_pdf import PdfPages
with PdfPages(out/'spectra.pdf') as pdf:
    for T in temps:
        fig,axes = plt.subplots(3,2,figsize=(12.8,13.8))
        fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.95,wspace=.025,hspace=.035)
        for j,name in enumerate(['absolute','relative']):
            for i in range(3):
                ax = axes[i,j]
                ax.imshow(plt.imread(out/name/'kernel_spectra'/f'p{i+1:02d}_T_{plot._temperature_token(T)}.png'))
                ax.axis('off')
            axes[0,j].set_title(name.capitalize(),fontsize=21)
        pdf.savefig(fig,dpi=190)
        if T==1:
            fig.savefig(out/'T1.png',dpi=125)
            fig.savefig(out/'preview.png',dpi=46)
        plt.close(fig)

