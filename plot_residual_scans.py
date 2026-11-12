#!/usr/bin/env python3
"""Visualise the implicit NGKR equation as a function of trial acceleration."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt

def plot(filename,steps=None,output=None):
    q=np.atleast_2d(np.loadtxt(filename)); available=np.unique(q[:,0]).astype(int)
    steps=available[:6] if steps is None else np.asarray(steps,int)
    fig,ax=plt.subplots(len(steps),2,figsize=(10,2.7*len(steps)),squeeze=False,
                        constrained_layout=True)
    for row,n in enumerate(steps):
        z=q[q[:,0]==n]
        if z.shape[1]==10: _,t,a,R,v,K,F,Fext,muK,G=z.T
        else: _,t,a,R,v,K,F,muK,G=z.T; Fext=np.zeros_like(F)
        Ftotal=F+Fext
        cross=np.flatnonzero(G[:-1]*G[1:]<0)
        roots=[a[j]-G[j]*(a[j+1]-a[j])/(G[j+1]-G[j]) for j in cross]
        ax[row,0].plot(a,Ftotal,label=r'$\mathcal{F}_{\rm finite}+F_{\rm ext}$')
        if np.any(Fext): ax[row,0].plot(a,F,':',label=r'$\mathcal{F}_{\rm finite}$')
        ax[row,0].plot(a,muK,'--',label=r'$\bar\mu\mathcal{K}$')
        ax[row,1].plot(a,G,color='C3'); ax[row,1].axhline(0,color='k',lw=.8)
        for root in roots:
            ax[row,0].axvline(root,color='0.5',ls=':'); ax[row,1].axvline(root,color='0.5',ls=':')
        ax[row,0].set(ylabel='force',title=fr'step {n}, $t={t[0]:.4g}$')
        ax[row,1].set(ylabel=r'$G(a)$',title='roots: '+', '.join(f'{x:.3g}' for x in roots))
        for axy in ax[row]: axy.grid(alpha=.25); axy.set_xlabel(r'$a_{\rm trial}$')
        ax[row,0].legend(frameon=False,fontsize=8)
    output=output or Path(filename).stem+'-plot'
    fig.savefig(output+'.png',dpi=190); fig.savefig(output+'.pdf'); plt.close(fig)
    print(output+'.png',output+'.pdf')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('file')
    p.add_argument('--steps',nargs='*',type=int); p.add_argument('-o','--output')
    a=p.parse_args(); plot(a.file,a.steps,a.output)
