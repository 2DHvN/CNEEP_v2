"""Relative ELU control using KNEEP's original SAOU temperature training loop."""
import argparse
import csv
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

parser = argparse.ArgumentParser()
parser.add_argument("kneep", type=Path)
parser.add_argument("indices", nargs="*", type=int, choices=(1,2,3))
parser.add_argument("--gpu", type=int, default=0)
args = parser.parse_args()
sys.path.insert(0, str(args.kneep.resolve()))
from scripts import saou_temperature as exp
from scripts import plot_saou_temperature as plot
from models.saou import theoretical_epr_gram
from shell_force import ShellAbsoluteConv2d
from utils import training

out = Path("elu_relative_T1")
out.mkdir(exist_ok=True)
config = exp.ExperimentConfig()
ti = config.temperatures.index(1.)
device = torch.device("cuda", args.gpu)
torch.cuda.set_device(device)
torch.set_num_threads(3)


def relative_forward(self, field):
    r = self.radius
    w = self.weight * self.mask
    # Reuse the masked center to subtract each neighbor's weight at the origin.
    center = F.pad(w.sum((2, 3), keepdim=True), (r,r,r,r))
    return F.conv2d(F.pad(field, (r,r,r,r), mode="circular"), w-center, self.bias)


def run(i):
    saou = exp._condition_saou(config, i, ti)
    train_seed, test_seed = exp._data_seeds(config, i, ti)
    target = theoretical_epr_gram(saou).sum(1)*saou.effective_dt
    def simulate(n, length, seed):
        return exp.simulate_trajectories(saou, n_trajectories=n, n_samples=length,
            burn_steps=config.burn_steps, seed=seed, simulation_device=device,
            storage_dtype=torch.float32, progress=False)
    print(time.ctime(), i+1, saou, target, train_seed, test_seed)
    train, val = exp._split_train_validation(simulate(config.train_trajectories,
        config.train_samples, train_seed), config.training.train_fraction)
    norm = training.channel_normalization(train)
    test = simulate(config.test_trajectories, config.test_samples, test_seed)
    for ri in range(config.repeats):
        seed = exp._training_seed(config,i,ti,ri)
        path = out/f"p{i+1}_s{seed}.pt"
        if path.exists():
            continue
        print(time.ctime(), i+1, "training", seed)
        def report(h):
            print(time.ctime(), i+1, seed, h["iteration"][-1], h["validation"][-1])
        result = training.train_model(train, val, config.training, model_seed=seed,
            device=device, hidden_channels=config.hidden_channels, hidden_layers=config.hidden_layers,
            activation=config.activation, normalization=norm, progress=False, history_callback=report)
        pred = training.predict_epr_branch_increments(result, test,
            batch_size=config.training.prediction_batch_size, device=device).mean(0, dtype=np.float64)
        assert np.isfinite(pred).all()
        exp._atomic_save_checkpoint(path, dict(relative=True, model=result.model.state_dict(),
            config=config, mean=result.mean, std=result.std, best=result.best_iteration,
            history=result.validation_losses, seed=seed, data_seeds=(train_seed,test_seed),
            prediction=pred, target=target))
        print(time.ctime(), "result", i+1, seed, pred, pred.sum())
        with (out/f"p{i+1}.csv").open("a", newline="") as f:
            csv.writer(f).writerow([seed,result.best_iteration,*pred])
    del train,val,test
    torch.cuda.empty_cache()


with patch.object(ShellAbsoluteConv2d, "forward", relative_forward):
    layer = ShellAbsoluteConv2d(2,4,3).to(device)
    x = torch.randn(1,2,10,10,device=device)
    ref = sum(F.conv2d(torch.roll(x,(3-u,3-v),(-2,-1))-x,layer.weight[:,:,u:u+1,v:v+1])
              for u,v in layer.mask[0,0].nonzero().tolist())
    torch.testing.assert_close(layer(x),ref,atol=1e-5,rtol=1e-4)
    for index in args.indices:
        run(index-1)

        values = np.loadtxt(out/f"p{index}.csv",delimiter=",",ndmin=2)[:,2:]/config.saou.dt
        truth = theoretical_epr_gram(exp._condition_saou(config,index-1,ti)).sum(1)
        def row(v,t,k):
            return dict(parameter_index=index,temperature_index=ti+1,temperature=1.,kernel_index=k,
                        theoretical_epr_rate=t,predicted_epr_mean=v.mean(),predicted_epr_std=v.std(ddof=1))
        from types import SimpleNamespace
        plot._make_figures(SimpleNamespace(**vars(config), dt=config.saou.dt),[row(values.sum(1),truth.sum(),-1)],
            [row(v,t,k) for k,(v,t) in enumerate(zip(values.T,truth))],out,out/f"p{index}",200)

