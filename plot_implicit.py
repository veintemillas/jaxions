#!/usr/bin/env python3
"""Plot one or more outputs from runNGKR_implicit.py."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt

def plot(files,output='implicit-NGKR-diagnostics'):
    fig,ax=plt.subplots(3,2,figsize=(10,9),sharex=True,constrained_layout=True)
    ax=ax.ravel(); longest=None
    for filename in files:
        q=np.atleast_2d(np.loadtxt(filename))
        if q.shape[1]==8: t,R,v,a,K,F,Fext,res=q.T
        else: t,R,v,a,K,F,res=q.T; Fext=np.zeros_like(F)
        Ftotal=F+Fext
        label=Path(filename).stem.replace('NGKR_implicit_','')
        kw=dict(label=label,lw=1.6,marker='o',ms=3)
        ax[0].plot(t,R,**kw); ax[1].plot(t,v,**kw); ax[2].plot(t,a,**kw)
        ax[3].plot(t,K,**kw); ax[4].plot(t,Ftotal,**kw)
        color=ax[4].lines[-1].get_color()
        if np.any(Fext): ax[4].plot(t,F,ls=':',lw=1,color=color)
        ax[4].plot(t,Ftotal+res,ls='--',lw=1.1,color=color)
        ax[5].plot(t,res,**kw)
        if longest is None or t[-1]>longest[-1]: longest=t
    if longest is not None:
        ax[0].plot(longest,np.cos(longest),'k:',label='NG')
        ax[1].plot(longest,-np.sin(longest),'k:',label='NG')
    labels=[r'$R/R_0$',r'$\dot R$',r'$R_0\ddot R$',r'$R_0\mathcal{K}$',
            'force',r'$\bar\mu\mathcal{K}-\mathcal{F}$']
    for axy,ylabel in zip(ax,labels):
        axy.set_ylabel(ylabel); axy.grid(alpha=.25); axy.legend(frameon=False,fontsize=8)
    ax[4].plot([],[],'k-',label=r'$\mathcal{F}_{\rm finite}+F_{\rm ext}$')
    ax[4].plot([],[],'k:',label=r'$\mathcal{F}_{\rm finite}$')
    ax[4].plot([],[],'k--',label=r'$\bar\mu\mathcal{K}$')
    ax[4].legend(frameon=False,fontsize=8)
    ax[5].axhline(0,color='k',lw=.8,ls=':')
    ax[4].set_xlabel(r'$(t-t_{\rm release})/R_0$')
    ax[5].set_xlabel(r'$(t-t_{\rm release})/R_0$')
    fig.savefig(output+'.png',dpi=190); fig.savefig(output+'.pdf'); plt.close(fig)
    print(output+'.png',output+'.pdf')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',nargs='+'); p.add_argument('-o','--output',default='implicit-NGKR-diagnostics')
    a=p.parse_args(); plot(a.files,a.output)
