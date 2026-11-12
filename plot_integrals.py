#!/usr/bin/env python3
"""Visualise the cutoff integrals recorded by runNGKR_minimal.py."""
from pathlib import Path
import argparse,re
import numpy as np
import matplotlib.pyplot as plt

def read_run(filename):
    first=Path(filename).read_text().splitlines()[0]
    ds=np.array([float(x) for x in re.findall(r'Fret_ds([0-9.eE+-]+)',first)])
    return np.atleast_2d(np.loadtxt(filename)),ds,('# ds0 ' in first)

def fits(ds,F,K):
    """Return dense curves for the unrestricted and fixed-residue fits."""
    q=np.arange(3); P=ds[:,None]**q
    z=np.linalg.lstsq(np.c_[P*np.log(1/ds[:,None]),P],F,rcond=None)[0]
    x=np.geomspace(ds.min(),ds.max(),300); X=x[:,None]**q
    free=np.c_[X*np.log(1/x[:,None]),X]@z
    c=np.polynomial.polynomial.polyfit(ds,F-K*np.log(ds),2)
    fixed=K*np.log(x)+np.polynomial.polynomial.polyval(x,c)
    return x,free,fixed,c

def plot_integrals(filename,indices=None,output=None):
    q,ds0,dynamic=read_run(filename); n=len(q); nd=len(ds0)
    if indices is None:
        # Beginning, largest acceleration spike, and representative evolution.
        indices=np.unique(np.clip([0,n//8,n//4,n//2,3*n//4,np.argmax(abs(q[:,3]))],0,n-1))
    indices=np.asarray(indices,int); output=output or Path(filename).stem+'-UV-diagnostics'
    fig,ax=plt.subplots(len(indices),2,figsize=(10,2.7*len(indices)),squeeze=False,
                        constrained_layout=True)
    for row,i in enumerate(indices):
        t,R,v,a,K,L0,C0=q[i,:7]
        ds=q[i,7:7+nd] if dynamic else ds0
        start=7+nd if dynamic else 7; F=q[i,start:start+nd]
        x,free,fixed,c=fits(ds,F,K)
        ax[row,0].plot(ds,F,'ko',label='recorded')
        ax[row,0].plot(x,free,label='free log + polynomial')
        ax[row,0].plot(x,fixed,'--',label=r'fixed residue $K\log\delta$')
        ax[row,0].set(xscale='log',ylabel=r'$F_{\rm ret}$',
                      title=fr'$t={t:.4f},\ R={R:.3f},\ \ddot R={a:.2f}$')
        sub=F-K*np.log(ds); xx=np.linspace(0,ds.max(),300)
        ax[row,1].plot(ds,sub,'ko',label=r'$F_{\rm ret}-K\log\delta$')
        ax[row,1].plot(xx,np.polynomial.polynomial.polyval(xx,c),'--',label='quadratic')
        ax[row,1].axhline(c[0],color='C3',lw=1,label=fr'$C_0={c[0]:.3g}$')
        ax[row,1].set(xlabel=r'$\delta_\sigma/R_0$',ylabel='log-subtracted force',
                      title=fr'$L_0+K={L0+K:.3g}$')
        for axy in ax[row]: axy.grid(alpha=.25); axy.legend(frameon=False,fontsize=8)
    ax[-1,0].set_xlabel(r'$\delta_\sigma/R_0$')
    fig.savefig(output+'.png',dpi=190); fig.savefig(output+'.pdf'); plt.close(fig)

    # A compact history plot locates bad UV fits before inspecting their rows.
    fig,ax=plt.subplots(3,1,figsize=(8,7),sharex=True,constrained_layout=True)
    ax[0].plot(q[:,0],q[:,3]); ax[0].set_ylabel(r'$R_0\ddot R$')
    ax[1].plot(q[:,0],q[:,5]+q[:,4]); ax[1].axhline(0,color='k',lw=.8,ls='--')
    ax[1].set_ylabel(r'$L_0+K$')
    ax[2].plot(q[:,0],q[:,6]); ax[2].set(xlabel=r'$t/R_0$',ylabel=r'$C_0$')
    for axy in ax: axy.grid(alpha=.25)
    fig.savefig(output+'-history.png',dpi=190); fig.savefig(output+'-history.pdf'); plt.close(fig)
    return indices

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('file'); p.add_argument('--indices',nargs='*',type=int)
    p.add_argument('-o','--output'); a=p.parse_args()
    print('plotted indices:',plot_integrals(a.file,a.indices,a.output))
