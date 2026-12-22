"""Project learned relative ELU forces onto center and shell rotations at stationarity."""
import csv
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from scripts import saou_temperature as exp
from shell_force import ShellForceKNEEP2D, ShellAbsoluteConv2d

root = Path(sys.argv[2])
device = torch.device("cuda")
torch.manual_seed(480)
torch.set_num_threads(2)


def relative_forward(self, x):
    w = self.weight * self.mask
    r = self.radius
    w = w - F.pad(w.sum((2,3),keepdim=True), (r,)*4)
    return F.conv2d(F.pad(x,(r,)*4,mode="circular"), w, self.bias)


def flatten(x):
    return x.transpose(0,1).reshape(x.size(1),-1)


@torch.no_grad()
def project(state):
    cfg = state["config"]
    model = ShellForceKNEEP2D(hidden_channels=cfg.hidden_channels, hidden_layers=cfg.hidden_layers,
                             activation=cfg.activation).to(device).eval()
    model.load_state_dict(state["model"])
    mean, std = (state[k].to(device).reshape(1,2,1,1) for k in ("mean","std"))
    # T = gamma = 1. Spatial mean in KNEEP yields a 1/L^2 conversion.
    L = cfg.saou.lattice_size
    gram = torch.zeros((5,5),device=device,dtype=torch.double)
    rhs = torch.zeros_like(gram)
    for x in fields.split(64):
        z = (x-mean)/std
        forces = model(torch.stack([z,z],1),return_forces=True)/(std*L**2)
        rx = torch.stack([-x[:,1],x[:,0]],1)
        bases = [rx]
        for k in range(1,5):
            mask = model.branches[k].rel_proj.mask
            bases.append(F.conv2d(F.pad(rx,(k,)*4,mode="circular"),
                                  mask.expand(2,1,-1,-1)/(8*k),groups=2))
        B = flatten(torch.stack(bases,1)).double()
        gram += B @ B.T
        rhs += flatten(forces).double() @ B.T
    return torch.linalg.solve(gram,rhs.T).T.cpu().numpy()


fields = torch.randn(1024,2,32,32,device=device)
with patch.object(ShellAbsoluteConv2d,"forward",relative_forward), (root/"projection.csv").open("w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["P","seed","branch","center","shell1","shell2","shell3","shell4"])
    for i in range(1,4):
        arr = []
        for seed in range(5,10):
            state = torch.load(root/f"p{i}_s{seed}.pt",map_location="cpu",weights_only=False)
            assert state["relative"] and state["seed"] == seed
            coeff = project(state)
            arr.append(coeff)
            for k,row in enumerate(coeff):
                writer.writerow([i,seed,k,*row])
        vals = np.array(arr)
        print(i, "mean", vals.mean(0).round(5), "center sd",vals[:,:,0].std(0,ddof=1).round(5),
              "totals",vals.sum(1).mean(0).round(5),flush=True)

