#!/usr/bin/env python3
"""Energy bookkeeping for the resolved R0/L=1/8 spectrum campaign.

The measurement files contain VIL-masked axion K and G spectra, but no
separate radial-mode energy.  We therefore integrate the spectra exactly and
show a *bookkeeping remainder*,

    E_rem(t) = E_ax(t=0) + E_s,straight - E_ax(t),

where E_s,straight is the straight-string radial-gradient plus potential
energy multiplied by the initial loop circumference.  E_rem is useful for an
energy-flow picture, but it must not be labelled a direct saxion measurement:
it also contains masking, boundary and discretisation residuals.
"""

from pathlib import Path
import re

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RUN_RE = re.compile(r"focus-data-msR(?P<msR>\d+)-q08-N(?P<N>\d+)$")

# Static-loop VIL calibration, READNE.txt.  The q=8 correction is tiny.
AXION_INTERCEPT = -16.99
AXION_SLOPE = 21.092
VOLUME_CUBIC = -7.95

# mu_s/(pi f_A^2), straight global string: radial gradient + potential only.
MU_S_OVER_PI_FA2 = 0.7843
E_SAXION_STRAIGHT = 2.0 * np.pi**2 * MU_S_OVER_PI_FA2
R2_AMPLITUDE = 0.43419463
R2_POWER = 0.50043178


def axion_initial_fit(msR0, qinv=8):
    """Return E_a,IC/(f_A^2 R0), including the calibrated volume correction."""
    return AXION_INTERCEPT + AXION_SLOPE*np.log(msR0) + VOLUME_CUBIC/qinv**3


def read_case(folder):
    match = RUN_RE.fullmatch(folder.name)
    if match is None:
        raise ValueError(folder)
    msR0 = float(match.group("msR"))
    N = int(match.group("N"))
    schedule = pd.read_csv(folder / "requested-schedule.csv")
    files = sorted((folder / "run" / "m").glob("axion.m.*"))
    if not files:
        raise FileNotFoundError(f"No spectra in {folder}")

    rows, spectra = [], []
    R0 = None
    for index, filename in enumerate(files):
        with h5py.File(filename, "r") as h5:
            t = float(h5.attrs["z"])
            L = float(h5.attrs["Physical size"])
            Kraw = np.asarray(h5["eSpectrum/sK_Vi/data"], dtype=float)
            Graw = np.asarray(h5["eSpectrum/sG_Vi/data"], dtype=float)
        if R0 is None:
            # The production schedules start at TI=0.1 and record t/R0.
            good = np.flatnonzero(np.abs(schedule["t_over_R0"].to_numpy()) > 0)
            j = int(good[0])
            R0 = (float(schedule.iloc[j].t) - float(schedule.iloc[0].t)) / float(schedule.iloc[j].t_over_R0)
        dk = 2*np.pi/L
        x = (np.arange(Kraw.size) + 0.5)*dk*R0
        K = Kraw/(R0**2*dk)
        G = Graw/(R0**2*dk)
        # Integral dx dEbar/dx = sum Ebin/R0.
        EK, EG = Kraw.sum()/R0, Graw.sum()/R0
        common = x <= msR0
        EKms = np.sum(K[common])*dk*R0
        EGms = np.sum(G[common])*dk*R0
        nearest = int(np.argmin(np.abs(schedule.t.to_numpy() - t)))
        rows.append(dict(msR0=msR0, log_msR0=np.log(msR0), N=N,
                         index=index, t=t, t_over_R0=float(schedule.iloc[nearest].t_over_R0),
                         tau_ms=float(schedule.iloc[nearest].tau_ms),
                         E_K=EK, E_G=EG, E_axion=EK+EG,
                         E_K_k_le_ms=EKms, E_G_k_le_ms=EGms,
                         E_axion_k_le_ms=EKms+EGms,
                         file=str(filename.relative_to(ROOT))))
        spectra.append((x, K, G))

    table = pd.DataFrame(rows)
    Eax0 = float(table.iloc[0].E_axion)
    Eaxfit = axion_initial_fit(msR0)
    table["E_saxion_straight"] = E_SAXION_STRAIGHT
    table["E_total_measured_anchor"] = Eax0 + E_SAXION_STRAIGHT
    table["E_total_fit_anchor"] = Eaxfit + E_SAXION_STRAIGHT
    table["E_remainder_measured_anchor"] = table.E_total_measured_anchor - table.E_axion
    table["E_remainder_fit_anchor"] = table.E_total_fit_anchor - table.E_axion
    # This controlled common band is available in every run.  Its complement
    # contains both k>ms axions and non-axionic energy, so call it a remainder.
    table["E_remainder_k_le_ms"] = table.E_total_measured_anchor - table.E_axion_k_le_ms
    return table, spectra


def load_all():
    cases = []
    for folder in sorted(ROOT.glob("focus-data-msR*-q08-N*")):
        if RUN_RE.fullmatch(folder.name):       # deliberately exclude AMR variants
            cases.append(read_case(folder))
    if not cases:
        raise RuntimeError(f"No resolved uniform q=8 runs found below {ROOT}")
    return cases


def make_plots(cases):
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(cases)))
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.7), constrained_layout=True)
    axh, axs, axe, axf = axes.flat

    summary = []
    for color, (tab, spectra) in zip(colors, cases):
        msR0 = tab.msR0.iloc[0]
        label = rf"$m_sR_0={msR0:g}$"
        axh.plot(tab.t_over_R0, tab.E_axion, color=color, lw=2, label=label)
        axh.plot(tab.t_over_R0, tab.E_axion_k_le_ms,
                 color=color, lw=1.15, ls="--", alpha=0.8)
        x, K, G = spectra[-1]
        final_spec = K + G
        dx = float(x[1] - x[0])
        msR2 = R2_AMPLITUDE * msR0**R2_POWER
        k2R0 = msR0 / msR2
        E_ir = float(np.sum(final_spec[x < k2R0])*dx)
        E_k2_ms = float(np.sum(final_spec[(x >= k2R0) & (x <= msR0)])*dx)
        E_ms_cut = float(np.sum(final_spec[x > msR0])*dx)
        nonzero = np.flatnonzero(final_spec > 0)
        x_cut = float(x[nonzero[-1]]) if nonzero.size else np.nan
        # A cutoff at x ~= msR0 is the explicit production momentum cap.
        capped_at_ms = bool(np.isfinite(x_cut) and x_cut < 1.05*msR0)
        axs.loglog(x, K+G, color=color, lw=1.8, label=label)
        summary.append(dict(
            msR0=msR0, log_msR0=np.log(msR0), N=int(tab.N.iloc[0]),
            E_axion_initial_measured=float(tab.E_axion.iloc[0]),
            E_axion_initial_fit=float(axion_initial_fit(msR0)),
            E_saxion_initial_straight=E_SAXION_STRAIGHT,
            E_total_initial_measured_anchor=float(tab.E_total_measured_anchor.iloc[0]),
            E_axion_final=float(tab.E_axion.iloc[-1]),
            E_axion_full_to_cutoff_final=float(tab.E_axion.iloc[-1]),
            msR2=msR2, k2R0=k2R0,
            E_axion_ir_k_lt_k2_final=E_ir,
            E_axion_k2_to_ms_final=E_k2_ms,
            E_axion_ms_to_cutoff_final=E_ms_cut,
            E_axion_k2_to_cutoff_final=E_k2_ms+E_ms_cut,
            kcut_over_ms=x_cut/msR0,
            full_spectrum_beyond_ms_available=not capped_at_ms,
            E_axion_k_le_ms_final=float(tab.E_axion_k_le_ms.iloc[-1]),
            E_K_final=float(tab.E_K.iloc[-1]), E_G_final=float(tab.E_G.iloc[-1]),
            E_remainder_final=float(tab.E_remainder_measured_anchor.iloc[-1]),
            E_remainder_k_le_ms_final=float(tab.E_remainder_k_le_ms.iloc[-1]),
            axion_fraction_final=float(tab.E_axion_k_le_ms.iloc[-1]/tab.E_total_measured_anchor.iloc[0]),
            axion_fraction_full_final=float(tab.E_axion.iloc[-1]/tab.E_total_measured_anchor.iloc[0]),
        ))

    summary = pd.DataFrame(summary).sort_values("msR0").reset_index(drop=True)
    for band in ("ir_k_lt_k2", "k2_to_ms", "ms_to_cutoff"):
        summary[f"fraction_total_initial_{band}"] = (
            summary[f"E_axion_{band}_final"] / summary.E_total_initial_measured_anchor)
        summary[f"fraction_final_axion_{band}"] = (
            summary[f"E_axion_{band}_final"] / summary.E_axion_full_to_cutoff_final)
    summary["fraction_total_initial_k2_to_cutoff"] = (
        summary.E_axion_k2_to_cutoff_final / summary.E_total_initial_measured_anchor)
    summary["fraction_final_axion_k2_to_cutoff"] = (
        summary.E_axion_k2_to_cutoff_final / summary.E_axion_full_to_cutoff_final)
    logm = summary.log_msR0.to_numpy()
    efinal = summary.E_axion_k_le_ms_final.to_numpy()
    coef, cov = np.polyfit(logm, efinal, 1, cov=True)
    slope, intercept = coef
    slope_err, intercept_err = np.sqrt(np.diag(cov))
    grid = np.linspace(logm.min(), logm.max(), 200)
    has_full = summary.full_spectrum_beyond_ms_available.to_numpy(dtype=bool)
    full_coef, full_cov = np.polyfit(
        logm[has_full], summary.E_axion_full_to_cutoff_final.to_numpy()[has_full],
        1, cov=True)
    full_slope, full_intercept = full_coef
    full_slope_err, full_intercept_err = np.sqrt(np.diag(full_cov))

    axh.set(xlabel=r"$(t-t_i)/R_0$", ylabel=r"energy$/\,(f_A^2R_0)$",
            title="Integrated axion spectral energy")
    axh.legend(ncol=2, fontsize=8)
    axh.text(0.03, 0.04, "solid: all stored modes\ndashed: $k\\leq m_s$",
             transform=axh.transAxes, fontsize=9)

    axs.set(xlabel=r"$x=kR_0$", ylabel=r"$d(E_a/R_0)/dx\,/f_A^2$",
            title="Final axion spectra")
    axs.set_ylim(bottom=1e-5)
    axs.legend(ncol=2, fontsize=8)

    axe.plot(logm, summary.E_axion_initial_measured, "o", color="0.35", label="initial spectra")
    axe.plot(grid, axion_initial_fit(np.exp(grid)), color="0.35", ls="--", label="initial fit")
    axe.plot(logm, efinal, "o", color="tab:blue", label=r"final spectra, $k\leq m_s$")
    axe.plot(grid, slope*grid+intercept, color="tab:blue", ls="--",
             label=rf"final fit: $({intercept:.1f}\pm{intercept_err:.1f})+({slope:.1f}\pm{slope_err:.1f})\log(m_sR_0)$")
    axe.plot(logm[has_full], summary.E_axion_full_to_cutoff_final.to_numpy()[has_full],
             "s", color="tab:red", label="final, all stored modes")
    axe.plot(grid, full_slope*grid+full_intercept, color="tab:red", ls=":",
             label=rf"full fit: $({full_intercept:.1f}\pm{full_intercept_err:.1f})+({full_slope:.1f}\pm{full_slope_err:.1f})\log(m_sR_0)$")
    axe.plot(logm[~has_full], summary.E_axion_full_to_cutoff_final.to_numpy()[~has_full],
             "s", mfc="none", mec="tab:red", ms=8, label=r"stored only to $m_s$")
    axe.set(xlabel=r"$\log(m_sR_0)$", ylabel=r"$E_a/(f_A^2R_0)$",
            title="Integrated final axion energy")
    axe.legend(fontsize=8)

    f_ir = summary.fraction_total_initial_ir_k_lt_k2.to_numpy()
    f_mid = summary.fraction_total_initial_k2_to_ms.to_numpy()
    f_uv = summary.fraction_total_initial_ms_to_cutoff.to_numpy()
    width = 0.22
    axf.bar(logm, f_ir, width=width, color="#3465a4", label=r"$k<k_2$")
    axf.bar(logm, f_mid, width=width, bottom=f_ir, color="#73b3d8",
            label=r"$k_2\leq k\leq m_s$")
    axf.bar(logm, f_uv, width=width, bottom=f_ir+f_mid, color="#f28e2b",
            label=r"$m_s<k\leq k_{\rm cut}$")
    # The open cap marks the run for which the orange component is unavailable.
    axf.plot(logm[~has_full], (f_ir+f_mid)[~has_full], "s", mfc="none",
             mec="black", ms=9, mew=1.4, label=r"spectrum capped at $m_s$")
    axf.set(xlabel=r"$\log(m_sR_0)$",
            ylabel=r"$E_a^{\rm final}/(E_{a,\rm IC}+E_{s,\rm IC}^{\rm straight})$",
            title="Final axion energy / total initial energy", ylim=(0, 1.05))
    axf.legend()

    fig.savefig(ROOT / "resolved-q08-energy-budget.png", dpi=180)
    fig.savefig(ROOT / "resolved-q08-energy-budget.pdf")
    summary["final_fit_intercept"] = intercept
    summary["final_fit_intercept_error"] = intercept_err
    summary["final_fit_slope"] = slope
    summary["final_fit_slope_error"] = slope_err
    return summary


def make_sector_plot(summary):
    """Test logarithmic IR/UV sectorisation around k2=1/R2."""
    logm = summary.log_msR0.to_numpy()
    ell_ir = np.log(summary.k2R0.to_numpy())
    ell_uv = np.log(summary.msR0.to_numpy()/summary.k2R0.to_numpy())
    Eir = summary.E_axion_ir_k_lt_k2_final.to_numpy()
    Euv = summary.E_axion_k2_to_ms_final.to_numpy()
    Euvcut = summary.E_axion_k2_to_cutoff_final.to_numpy()
    complete = summary.full_spectrum_beyond_ms_available.to_numpy(dtype=bool)

    summary["log_phase_space_ir"] = ell_ir
    summary["log_phase_space_k2_to_ms"] = ell_uv
    summary["C_ir_final"] = Eir/ell_ir
    summary["C_k2_to_ms_final"] = Euv/ell_uv
    summary["C_k2_to_cutoff_final"] = Euvcut/ell_uv

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.8, 4.7), constrained_layout=True)
    ax0.plot(logm, Eir, "o-", color="#3465a4", label=r"$E_a(k<k_2)$")
    ax0.plot(logm, Euv, "s-", color="#73b3d8", label=r"$E_a(k_2<k<m_s)$")
    ax0.plot(logm[complete], Euvcut[complete], "^-", color="#f28e2b",
             label=r"$E_a(k_2<k<k_{\rm cut})$")
    ax0.plot(logm[~complete], Euvcut[~complete], "^", mfc="none", mec="#f28e2b", ms=8)
    ax0.set(xlabel=r"$\log(m_sR_0)$", ylabel=r"$E_a/(f_A^2R_0)$",
            title="Final energy on either side of $k_2$")
    ax0.legend(fontsize=9)

    ax1.plot(logm, Eir/ell_ir, "o-", color="#3465a4",
             label=r"$E_a(k<k_2)/\log(k_2R_0)$")
    ax1.plot(logm, Euv/ell_uv, "s-", color="#73b3d8",
             label=r"$E_a(k_2<k<m_s)/\log(m_s/k_2)$")
    ax1.plot(logm[complete], (Euvcut/ell_uv)[complete], "^-", color="#f28e2b",
             label=r"$E_a(k_2<k<k_{\rm cut})/\log(m_s/k_2)$")
    ax1.axhline(2*np.pi**2, color="0.3", ls=":", lw=1.3,
                label=r"thin-string coefficient $2\pi^2$")
    ax1.axhline(AXION_SLOPE, color="0.55", ls="--", lw=1.1,
                label=rf"static-loop fit coefficient ${AXION_SLOPE:g}$")
    ax1.set(xlabel=r"$\log(m_sR_0)$", ylabel="energy per logarithmic interval",
            title="Logarithmic-sector test")
    ax1.legend(fontsize=8)
    fig.savefig(ROOT / "resolved-q08-log-sectorization.png", dpi=180)
    fig.savefig(ROOT / "resolved-q08-log-sectorization.pdf")
    return summary


def main():
    cases = load_all()
    history = pd.concat([case[0] for case in cases], ignore_index=True)
    summary = make_plots(cases)
    summary = make_sector_plot(summary)
    history.to_csv(ROOT / "resolved-q08-energy-history.csv", index=False)
    summary.to_csv(ROOT / "resolved-q08-energy-summary.csv", index=False)
    print(summary[["msR0", "N", "E_axion_initial_measured", "E_axion_initial_fit",
                   "E_axion_k_le_ms_final", "E_axion_full_to_cutoff_final",
                   "E_axion_ir_k_lt_k2_final", "E_axion_k2_to_ms_final",
                   "E_axion_ms_to_cutoff_final", "E_axion_k2_to_cutoff_final",
                   "kcut_over_ms", "full_spectrum_beyond_ms_available",
                   "axion_fraction_final", "axion_fraction_full_final"]].to_string(index=False))
    print(f"\nStraight-string saxion estimate: {E_SAXION_STRAIGHT:.6f} f_A^2 R0")
    print("Wrote resolved-q08-energy-{history,summary}.csv, energy-budget.{png,pdf},")
    print("and resolved-q08-log-sectorization.{png,pdf}")


if __name__ == "__main__":
    main()
