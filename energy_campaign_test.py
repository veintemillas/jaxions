"""Small uniform-grid 2DCYL campaign measuring only the exact energy split.

Pilot points: msR0 = 16, 24, 32, 48, 64 at R0/L = 1/4.  Every ordinary
measurement requests only MEAS_ENERGY (256).  A separated post-focus state
and the final state additionally request MEAS_3DMAP (4096), which writes a
restartable full cylindrical configuration.
"""

from contextlib import contextmanager
from pathlib import Path
import math
import os
import shutil

import numpy as np
import pandas as pd
import caxion23loops as ca


ROOT = Path(__file__).resolve().parent
TI = 0.1
QINV = 4
TARGETS = (16, 24, 32, 48, 64)
MEAS_ENERGY = 256
MEAS_CONFIG = 4096


def next_power_of_two(x):
    return 1 << math.ceil(math.log2(x))


def t2_over_R0(msR0):
    return np.pi/2 - 1.05706892/np.log(msR0) - 0.38724176/np.sqrt(msR0)


def tc_over_R0(msR0):
    return np.pi/2 - 1.01779643/np.log(msR0) - 0.14858526/np.log(msR0)**2


def manifest():
    rows = []
    for msR0 in TARGETS:
        N = next_power_of_two(QINV*msR0**1.5)
        R0 = N/QINV
        msa = msR0/R0
        rows.append(dict(msR0=msR0, qinv=QINV, N=N, L=float(N), R0=R0,
                         msa=msa, resolution_bound=1/np.sqrt(msR0),
                         points_per_bound=(1/np.sqrt(msR0))/msa))
    return pd.DataFrame(rows)


MANIFEST = manifest()


def schedule(msR0, R0, msa):
    t2 = TI + t2_over_R0(msR0)*R0
    tc = TI + tc_over_R0(msR0)*R0
    tend = TI + np.pi*R0

    # Cheap coverage of the adiabatic era plus dense coverage in nonlinear
    # time tau=ms(t-tc).  The small-log pilots do not all reach tau=100
    # before pi R0, so clip the requested interval at the physical endpoint.
    pre = np.linspace(TI, max(TI, tc-12/msa), 12)
    tau_max = msa*(tend-tc)
    tau = np.linspace(max(-12.0, msa*(TI-tc)), tau_max, 80)
    nonlinear = tc + tau/msa
    separated = tc + 0.5*(tend-tc)
    times = np.unique(np.r_[pre, TI + 0.5*(t2-TI), t2, nonlinear,
                            separated, tend])
    times = times[(times >= TI) & (times <= tend)]
    config_targets = np.array([separated, tend])
    config_indices = {int(np.argmin(abs(times-x))) for x in config_targets}
    return times, t2, tc, config_indices


@contextmanager
def pushd(path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def run_case(row, ranks=1, threads=8, overwrite=False):
    tag = f"msR{int(row.msR0):04d}-q{QINV:02d}-N{int(row.N):05d}"
    work = ROOT/f"energy-data-{tag}"
    run_dir = work/"run"
    times, t2, tc, config_indices = schedule(row.msR0, row.R0, row.msa)
    done = run_dir/"m"/f"axion.m.{len(times)-1:05d}"
    if done.exists() and not overwrite:
        print(f"SKIP complete: {tag}", flush=True)
        return
    if run_dir.exists() and not overwrite:
        print(f"SKIP existing/incomplete: {tag}", flush=True)
        return
    if run_dir.exists():
        shutil.rmtree(run_dir)

    work.mkdir(parents=True, exist_ok=True)
    shared_aux = (ROOT/"../../newtest/aux").resolve()
    assert shared_aux.is_dir(), f"Missing shared aux: {shared_aux}"
    aux = work/"aux"
    if not aux.exists():
        aux.symlink_to(shared_aux, target_is_directory=True)

    meas = [MEAS_ENERGY | (MEAS_CONFIG if i in config_indices else 0)
            for i in range(len(times))]
    (work/"measfile.dat").write_text(
        "ct meas map mask kgv\n" +
        "".join(f"{t:.10f} {m:d} 0 0 3\n" for t, m in zip(times, meas)))
    pd.DataFrame(dict(
        t=times, t_over_R0=(times-TI)/row.R0,
        tau_ms=row.msa*(times-tc), meas=meas,
        save_configuration=[bool(m & MEAS_CONFIG) for m in meas],
    )).to_csv(work/"requested-schedule.csv", index=False)

    print(f"RUN {tag}: msa={row.msa:g} <= {row.resolution_bound:g}, "
          f"margin={row.points_per_bound:.2f}, measurements={len(times)}, "
          f"configs={len(config_indices)}", flush=True)
    with pushd(work):
        ca.simu(R=row.R0, msa=row.msa, N=int(row.N), Nz=int(row.N),
                Ng=4, Np=ranks, omp=threads, gpu=True, ic="loop",
                theta_method="solid_angle", amr=.25, n_save=len(times), verb=1,
                options=(" --maxamr 0 --lowmemGPU --meas 0 --strmeas 0"),
                outdir="run", plota=False)


def run_all(ranks=1, threads=8, overwrite=False, selected=None):
    table = MANIFEST if selected is None else MANIFEST[MANIFEST.msR0.isin(selected)]
    print(table.to_string(index=False))
    for row in table.itertuples(index=False):
        run_case(row, ranks=ranks, threads=threads, overwrite=overwrite)


if __name__ == "__main__":
    MANIFEST.to_csv(ROOT/"energy-test-manifest.csv", index=False)
    run_all()
