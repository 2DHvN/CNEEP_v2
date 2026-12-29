"""Stationary, periodic two-temperature SAOU. Run on CUDA from CNEEP_v2.
Complex notation z=u+iv, both coordinates even. Unit mobility, gamma=1.
kappa=0 is the unmodified P3 drift. Bonds (if present) have energy
kappa |z_i-z_j|^2/2. Positive bath power goes from system into bath.
"""
from pathlib import Path
import sys
import csv
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"data"/"SAOU"))
from saou_model import make_annular_shells

L=64
N=L*L
dt=.002
out=Path("thermal_square")
out.mkdir(exist_ok=True)
dev="cuda"
torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(20261223)
def tensor(a):
    return torch.as_tensor(a, device=dev)
def grids(a):
    return np.asarray(a.detach().cpu()).reshape(L,L)
def output(a):
    return a.detach().cpu().numpy()
def realspace(C):
    temp=torch.fft.ifft2(C.reshape(L,L,L,L),dim=(0,1))
    return torch.fft.fft2(temp,dim=(2,3)).reshape(N,N)
def solve(kappa):
    x=torch.arange(N,device=dev)
    Y,X=x//L,x%L
    hot=(Y>=16)&(Y<48)&(X>=16)&(X<48)
    T=1.+2.*hot.double()
    lookup=((Y[:,None]-Y)%L*L+(X[:,None]-X)%L).int()
    w=np.zeros((L,L))
    w[0,0]=.6
    for sh in make_annular_shells([1,2,3,4],[0.,.3,0.,.3]):
        for (dy,dx),wt in zip(sh.offsets,sh.weights):
            w[dy,dx]+=sh.amplitude*wt
            w[0,0]-=sh.amplitude*wt
    h=np.zeros_like(w)
    h[0,0]=1+4*kappa
    h[0,1]=h[0,-1]=h[1,0]=h[-1,0]=-kappa
    omega=tensor(np.fft.fft2(w).real.copy()).flatten()
    lam=-tensor(np.fft.fft2(h).real.copy()).flatten()+1j*omega
    # In the unitary Fourier basis, (lambda_p+lambda_q*) C_pq = -4 T_hat(p-q).
    temp=torch.fft.fft2(T.view(L,L),norm="forward").flatten()[lookup]
    denom=lam[:,None]+lam.conj()
    Cq=-4*temp/denom
    C=realspace(Cq)
    A=realspace(lam[:,None]*Cq+2*temp) # <Strat dz_i z_j*> / dt
    assert (A+A.mH).abs().max()<1e-10
    W=tensor(w).flatten()[lookup]
    F=-tensor(h).flatten()[lookup]+1j*W
    assert (F@C+2*torch.diag(T)-A).abs().max()<1e-10
    # For circular Gaussian z, the probability velocity is (F+2 diag(T) C^-1) z.
    chol=torch.linalg.cholesky(C)
    B=F+2*T[:,None]*torch.cholesky_inverse(chol)
    ep=(A*B.conj()).real.sum(1)/T
    P=(W*A.imag).sum(1)
    Q=(F.conj()*A).real.sum(1)
    exchange=-W*C.imag # skew transfer of |z|^2/2, not the bath heat
    transfer=exchange.sum(1)
    def flux(M):
        return [(-kappa*M[x,j].real) for j in (Y*L+(X+1)%L, (Y+1)%L*L+X)]
    jx,jy=flux(A)
    def divergence(jx,jy):
        return jx+jy-jx[Y*L+(X-1)%L]-jy[(Y-1)%L*L+X]
    div=divergence(jx,jy)
    assert (P-Q-div).abs().max()<1e-10
    assert abs((ep-Q/T).sum())<1e-8 and ep.min()>-1e-10
    if not kappa:
        assert (transfer-2*T+C.diagonal().real).abs().max()<1e-10
    # Homogeneous controls are diagonal in Fourier space. Swapping the baths
    # is equivalent to subtracting the hot-square solution from uniform T=4.
    unit=(2*omega.square()/(-lam.real)).mean().item()
    Qswap=4*unit-Q
    print("kappa",kappa,"T1 uniform rate",unit,"EP",ep.sum().item(),
          "hot/cold Q",Q[hot].sum().item(),Q[~hot].sum().item(),
          "P",P.sum().item(),"J",div[hot].sum().item(),
          "skew",transfer[hot].sum().item(),flush=True)
    # Exact finite-step reference for antisymmetrized endpoint measurements.
    M=torch.exp(lam*dt)
    lag=realspace(M[:,None]*Cq)
    Adt=(lag-lag.mH)/(2*dt)
    px=(W*Adt.imag).sum(1)
    dx=divergence(*flux(Adt))
    # Exact Gaussian transition z' = exp(F dt) z + eta.
    eta=torch.linalg.cholesky(realspace(-torch.expm1(dt*denom)*Cq)).cfloat()
    B=B.cfloat()
    del lag,Cq,denom,temp,lookup,F,Adt
    vals=dict(T=T,variance=C.diagonal().real/2,ep=ep,Q=Q,P=P,jx=jx,jy=jy,div=div,
              transfer=transfer,Qswap=Qswap,finiteP=px,finiteJ=dx)
    saved={key:grids(value) for key,value in vals.items()}
    saved["unit"]=unit
    batch=1024
    chol=chol.cfloat()
    M=M.cfloat().view(1,L,L)
    def apply(z,k):
        return torch.fft.ifft2(torch.fft.fft2(z)*k)
    def inner(a,b):
        return (a.conj()*b).real
    def dotW(z):
        return 1j*apply(z,omega.float().view(1,L,L))
    stats=[]
    for seed in range(8):
        g=torch.Generator(device=dev).manual_seed(5120+seed)
        def noise():
            return torch.randn(N,batch,device=dev,dtype=torch.complex64,generator=g)
        acc=torch.zeros(5,L,L,dtype=torch.float64,device=dev)
        for _ in range(16):
            z=(chol@noise()).T.contiguous().view(batch,L,L)
            # Conditional local EPR estimator using the known stationary score.
            cur=(B @ z.view(batch,N).T).T
            acc[4]+=(cur.abs().square().sum(0)/T).view(L,L)
            z1=apply(z,M)+(eta@noise()).T.contiguous().view(batch,L,L)
            mid=(z+z1)/2
            vel=(z1-z)/dt
            # Omit total time derivatives of local energies; their stationary mean vanishes.
            acc[0]+=inner(dotW(mid),vel).sum(0)
            acc[1]-=inner(z,dotW(z)).sum(0)
            for axis in (1,2):
                acc[4-axis]+=.5*kappa*(inner(mid,vel.roll(-1,axis))-inner(vel,mid.roll(-1,axis))).sum(0)
        stats.append(acc/(16*batch))
    p,sk,u,v,epr=torch.stack(stats).transpose(0,1)
    j=u-u.roll(1,2)+v-v.roll(1,1)
    for name,val in (("ep",epr),("P",p),("skew",sk),("jx",u),("jy",v),("J",j),("Q",p-j)):
        saved["sample_"+name]=output(val)
    saved["dt"]=dt
    np.savez_compressed(out/f"k{int(kappa)}.npz",**saved)
    print("site EP RMSE", (epr.mean(0).flatten()-ep).square().mean().sqrt().item())
    rows=[]
    for name,arr,truth,finite in [
            ("skew_out",sk,transfer,transfer),("bond_out",j,div,dx),
            ("drive",p,P,px),("bath",p-j,Q,px-dx)]:
        for label,mask in [("center",hot),("outside",~hot)]:
            vs=arr[:,mask.view(L,L)].sum(1)
            row=[kappa,label,name,truth[mask].sum().item(),finite[mask].sum().item(),
                 vs.mean().item(),vs.std().item()/8**.5,*output(vs)]
            print(label,name,np.round(row[3:7],5),flush=True)
            rows.append(row)
    # Require consistency of sampled rates with the lag-covariance calculation.
    for row in rows:
        assert abs(row[4]-row[5]) < 6*row[6]+1e-7, row
    return rows

if __name__=="__main__":
    rows=solve(0.)+solve(1.)
    with (out/"rates.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["kappa","region","observable","continuous","finite_dt","sample_mean","SE",*[f"seed{s}" for s in range(5120,5128)]])
        writer.writerows(rows)

