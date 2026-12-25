# Local activity and radius in the Lorentzian AMB run

The benchmark is the active contribution to the whole-box midpoint EPR of
the discrete solver, with dx = 1, dt = 0.01, lambda = -1, ell = 8, D = 0.01.
The experiment replays 3 test trajectories of 100,000 steps at each g.
Changing the diagnostic gradient does not change those trajectories, the
nonlocal term, the mobility ratio or the active drift in the simulator.
The reference is a consistency check against this particular discretization.
No continuum extrapolation is implied.

At midpoint field u, define the rate as
    - sum_x dphi(x) P[lambda |G u|^2 + g |G_iso psi|^2](x) / (D dt).
P has symbol q_iso / q_8 on the nonzero noise modes and zero on null modes.
Both symbols are sums of squared derivative symbols. G_iso uses transverse
smoothing [0.2,0.6,0.2] times the centered first derivative. Sobel uses
[0.25,0.5,0.25] and Scharr uses [3,10,3]/16. D2 through D8 are axis-aligned
centered derivatives of the indicated formal order.

## Three signed decompositions

All distances are periodic Chebyshev distances. Every product is assigned to
the larger radius of its two sources. R >= 3 is the full result minus the
cumulative R <= 2 result. R <= 1 includes the center in the raw convention.

* factored shifts P to the increment by self-adjointness. For each radius
  only the input offsets of the gradient around its own center are counted.
* anchored measures source distances relative to the increment at x.
  With K(a,b) = sum_z P(z) G(a-z) dot G(b-z), each source is u(x+a)-u(x).
  The cumulative rate restricts both a,b to the radius. The zero row sums
  of K guarantee that subtracting u(x) preserves the full force. The
  truncated force is invariant under a uniform shift of u.
* raw uses the same K with u(x+a) directly. It gives the same full rate but
  different partial rates. This sensitivity is a bookkeeping ambiguity.

The CNN may fit a different force at each radius. CNN increments need not
equal any of these signed allocations. The original solver reference ISO
is mathematically exact for the benchmark by construction.

## Reproduction

From CNEEP_v2 with sibling KNEEP, LRAMB and therm_lam1 directories, run
python -m scripts.therm_stencils on one visible GPU and then
python -m scripts.plot_therm_stencils. The saved test active rates in gpu64
are checked step by step. The simulator is initialized from the original
burned fields and advances the same noise generator as the training script.
The full rate and the directly truncated kernel are separately verified.

Output under therm_lam1/stencils includes shells.csv (three allocations),
total.csv (SD over trajectory means, paired bias, single-step SD and RMSE),
windows.csv (non-overlapping time averages and paired errors), checks.csv
and per-step arrays case*.npz. SD uses ddof=1. Window SD describes temporal
variability and does not presume independent windows. Signed errors use
estimate minus solver, relative to the solver mean where given as percent.
