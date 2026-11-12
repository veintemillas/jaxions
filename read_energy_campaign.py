"""Read and plot the exact axion/saxion energy pilot campaign."""

from pathlib import Path
import re

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PATTERN = re.compile(r"energy-data-msR(?P<msR>\d+)-q04-N(?P<N>\d+)$")


def read_file(filename):
    with h5py.File(filename, "r") as h5:
        en = h5["energy"].attrs
        t = float(h5.attrs["z"])
        ka = float(en["Axion Kinetic"])
        ga = sum(float(en[f"Axion Gr {axis}"]) for axis in "XYZ")
        va = float(en["Axion Potential"])
        ks = float(en["Saxion Kinetic"])
        gs = sum(float(en[f"Saxion Gr {axis}"]) for axis in "XYZ")
        vs = float(en["Saxion Potential"])
    return t, ka, ga, va, ks, gs, vs


def load_all():
    rows = []
    for folder in sorted(ROOT.glob("energy-data-msR*-q04-N*")):
        match = PATTERN.fullmatch(folder.name)
        if match is None:
            continue
        schedule = pd.read_csv(folder/"requested-schedule.csv")
        msR0, N = float(match.group("msR")), int(match.group("N"))
        R0 = N/4
        for index, filename in enumerate(sorted((folder/"run"/"m").glob("axion.m.*"))):
            try:
                t, ka, ga, va, ks, gs, vs = read_file(filename)
            except (KeyError, OSError):
                continue
            j = int(np.argmin(abs(schedule.t.to_numpy()-t)))
            scale = R0
            ea, es = ka+ga, ks+gs+vs
            rows.append(dict(msR0=msR0, N=N, index=index, t=t,
                             t_over_R0=float(schedule.iloc[j].t_over_R0),
                             tau_ms=float(schedule.iloc[j].tau_ms),
                             K_axion=ka/scale, G_axion=ga/scale, V_axion=va/scale,
                             K_saxion=ks/scale, G_saxion=gs/scale, V_saxion=vs/scale,
                             E_axion=ea/scale, E_saxion=es/scale,
                             E_total=(ea+va+es)/scale))
    return pd.DataFrame(rows)


def plot(frame):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(.08, .92, frame.msR0.nunique()))
    summary = []
    for color, (msR0, data) in zip(colors, frame.groupby("msR0")):
        data = data.sort_values("t")
        total0 = data.E_total.iloc[0]
        axes[0].plot(data.t_over_R0, data.E_axion/total0, color=color,
                     label=rf"$m_sR_0={msR0:g}$")
        axes[0].plot(data.t_over_R0, data.E_saxion/total0, color=color, ls="--")
        axes[1].plot(data.t_over_R0, data.E_total/total0-1, color=color)
        summary.append(dict(msR0=msR0, N=int(data.N.iloc[0]),
                            axion_initial_fraction=data.E_axion.iloc[0]/total0,
                            axion_final_fraction=data.E_axion.iloc[-1]/total0,
                            saxion_final_fraction=data.E_saxion.iloc[-1]/total0,
                            relative_energy_drift=data.E_total.iloc[-1]/total0-1))
    axes[0].set(xlabel=r"$(t-t_i)/R_0$", ylabel=r"$E_i/E_{\rm tot}(t_i)$",
                title="Exact energy partition")
    axes[0].text(.03, .04, "solid: axion $K+G$\ndashed: saxion $K+G+V$",
                 transform=axes[0].transAxes)
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].axhline(0, color="0.4", lw=1)
    axes[1].set(xlabel=r"$(t-t_i)/R_0$",
                ylabel=r"$E_{\rm tot}(t)/E_{\rm tot}(t_i)-1$",
                title="Energy-conservation check")
    fig.savefig(ROOT/"energy-test-history.png", dpi=180)
    fig.savefig(ROOT/"energy-test-history.pdf")
    return pd.DataFrame(summary)


def main():
    frame = load_all()
    if frame.empty:
        raise RuntimeError("No completed energy measurements found")
    summary = plot(frame)
    frame.to_csv(ROOT/"energy-test-history.csv", index=False)
    summary.to_csv(ROOT/"energy-test-summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
