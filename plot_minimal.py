#!/usr/bin/env python3
"""Read minimal-NGKR text files and plot trajectories and halving times."""
from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt

CFT = 0.034668629153333574

def half_time(t,R):
    """Linearly interpolate the first inward crossing R=R0/2."""
    j=np.flatnonzero(R<=.5)
    if not len(j): return np.nan
    i=j[0]; return t[i-1]+(.5-R[i-1])*(t[i]-t[i-1])/(R[i]-R[i-1])

def plot_files(files,output='minimal-NGKR-summary'):
    """Plot cos(t)-R(t), velocity, acceleration, and T_1/2(calT)."""
    runs=[]
    for name in map(Path,files):
        q=np.loadtxt(name); L=float(re.search(r'_L([-+0-9.eE]+)',name.stem).group(1))
        t,R,v,a=q[:,:4].T; th=half_time(t,R)
        runs.append((CFT+L,L,t,R,v,a,1-th/(np.pi/3)))
    runs.sort(key=lambda x:x[0])

    fig,ax=plt.subplots(2,2,figsize=(11,7.5),constrained_layout=True)
    for calT,L,t,R,v,a,Th in runs:
        label=fr'$\mathcal{{T}}={calT:.3g}$'
        ax[0,0].plot(t,np.cos(t)-R,label=label)
        ax[0,1].plot(t,v,label=label)
        ax[1,0].plot(t,a,label=label)
    x=np.array([r[0] for r in runs]); y=np.array([r[-1] for r in runs])
    ok=np.isfinite(y); ax[1,1].plot(x[ok],y[ok],'o-')
    ax[0,0].set(xlabel=r'$t/R_0$',ylabel=r'$\cos(t/R_0)-R/R_0$')
    ax[0,1].set(xlabel=r'$t/R_0$',ylabel=r'$\dot R$')
    ax[1,0].set(xlabel=r'$t/R_0$',ylabel=r'$R_0\ddot R$')
    ax[1,1].set(xlabel=r'$\mathcal{T}=c_{\rm FT}+\log(m_sR_0)$',
                ylabel=r'$T_{1/2}=1-t_{1/2}/(\pi/3)$')
    for axy in ax.flat: axy.grid(alpha=.25)
    ax[0,0].legend(frameon=False,fontsize=8,ncol=2)
    fig.savefig(f'{output}.png',dpi=200); fig.savefig(f'{output}.pdf')
    np.savetxt(f'{output}.csv',np.c_[x,y],delimiter=',',comments='',
               header='calT,T_half')
    return fig,np.c_[x,y]

if __name__=='__main__':
    import sys,glob
    files=sys.argv[1:] or glob.glob('NGKR_minimal_L*.txt')
    if not files: raise SystemExit('usage: python3 plot_minimal.py NGKR_minimal_L*.txt')
    _,table=plot_files(files); print(table)
