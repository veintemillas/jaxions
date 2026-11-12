# Minimal implicit NG+KR solver

`runNGKR_implicit.py` evaluates the renormalised retarded force directly,
without fitting several finite `delta_sigma` regulators.  On each step it
assumes a linear acceleration between the last accepted point and a trial
endpoint.  The corresponding cubic `R(t)` segment enters the retarded
integral, and a scalar root solve imposes the endpoint equation of motion.

In the conventions of the code the raw kernel behaves as `-K/u`, with
`u=t-tr`.  It therefore integrates `kernel + K/u` for `u < Delta` and returns

    Ffinite = integral - K*log(4)
    (CFT + log(ms*Delta))*K = Ffinite .

Run a short diagnostic with

    python3 runNGKR_implicit.py 4 --dt 0.0025 --steps 5 --tag test

The output columns are `t R v a K Ffinite EOM_residual`.

The first smoke tests find an outward branch whose initial acceleration is
timestep dependent.  This is not being presented as a physical result: it is
the next diagnostic of the instantaneous-release limit.  The implementation
must be checked for Delta independence, near-end cancellation, convergence in
the number of Gaussian points, and root/branch selection before long runs.
