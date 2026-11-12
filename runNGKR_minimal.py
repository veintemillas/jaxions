#!/usr/bin/env python3
"""Minimal renormalised NG+KR circular-loop solver.

Units are R0=1 and pi*fA^2=1.  The loop is held static before release and
its later force is calculated from its complete retarded history.
"""
import numpy as np
from scipy.optimize import brentq, newton

# Finite part of the straight-string tension measured in the field theory:
# mu_FT(rho)/(pi*fA^2) = log(ms*rho) + CFT.
CFT = 0.034668629153333574
DEFAULT_DS = (.02,.03,.04,.06,.08,.12)

def _h(to, Ro, vo, tr, Rr, vr, ar):
    """Raw radial KR-force integrand for a circular loop in Minkowski space.

    ``o`` means observation time and ``r`` retarded time, e.g.
    Ro=R(to), Rr=R(tr), and ar=Rddot(tr).  Notice that the integrand knows
    the retarded acceleration ar, but not the unknown current acceleration.
    """
    # u is the light-travel time.  P is the Jacobian generated when the
    # retarded Green function is integrated over the circular worldsheet.
    u=to-tr; P=2*u*Rr+vr*(Rr*Rr+u*u-Ro*Ro)
    # X is sin(phi)^2 at the retarded intersection.  Its square root causes
    # the integrable 1/sqrt(tr-ti) caustic at the far side of the loop.
    X=np.abs(1-(Rr*Rr+Ro*Ro-u*u)**2/(4*Rr*Rr*Ro*Ro))
    # B contains only the accepted past trajectory R(tr), Rdot(tr), Rddot(tr).
    B=-vr*(-u*u-Rr*Rr+Ro*Ro-2*u*Rr*vr)*P+2*u*Rr*Rr*ar*P
    B-=Rr*(u*u+Rr*Rr-Ro*Ro+2*u*Rr*vr)*(2*Rr*(vr*vr-1)+ar*(Rr*Rr+u*u-Ro*Ro))
    return -2*(1-vo*vo)**1.5*B/(Rr*Ro*np.sqrt(X)*P*P)

def Fret(To, Ro, vo, history, ds):
    """Linearly interpolate R,v,a and evaluate the exact kernel anywhere."""
    tr,R,v,a=map(np.asarray,history)
    def lin(x,y):
        x=np.asarray(x); return np.interp(x.ravel(),tr,y).reshape(x.shape)
    def state(x): return lin(x,R),lin(x,v),lin(x,a)
    def root(fun):
        y=fun(tr); exact=np.flatnonzero(np.abs(y)<1e-10)
        if len(exact): return tr[exact[-1]]
        j=np.flatnonzero(y[:-1]*y[1:]<0)[-1]
        return brentq(fun,tr[j],tr[j+1])
    ti=root(lambda x: To-x-Ro-state(x)[0])
    def one(d):
        tf=root(lambda x: (To-x)**2-Ro**2-state(x)[0]**2
                            +2*Ro*state(x)[0]*np.cos(d/Ro))
        # tr=ti+s^2 removes the far 1/sqrt(tr-ti) caustic.  Eight-point
        # Gauss integration on every history interval respects changes in a.
        def g(s):
            x=ti+s*s; r,w,a=state(x)
            return 2*s*_h(To,Ro,vo,x,r,w,a)
        edges=np.r_[ti,tr[(tr>ti)&(tr<tf)],tf]
        edges=np.sqrt(edges-ti); xg,wg=np.polynomial.legendre.leggauss(8)
        lo,hi=edges[:-1],edges[1:]; mid=(lo+hi)/2; half=(hi-lo)/2
        return np.sum(half[:,None]*wg*g(mid[:,None]+half[:,None]*xg))
    ans=np.array([one(d) for d in np.atleast_1d(ds)])
    return ans if np.ndim(ds) else ans[0]

def uvfit(ds,F,p=2):
    """Fit F=sum L_j ds^j log(1/ds)+sum C_j ds^j.

    L[0] measures the logarithmic divergence and C[0] its finite part.
    This unrestricted fit is retained as a diagnostic of the expected
    relation L[0]=-K; the evolution below imposes that known local residue.
    """
    ds=np.asarray(ds); q=np.arange(p+1); P=ds[:,None]**q
    z=np.linalg.lstsq(np.c_[P*np.log(1/ds[:,None]),P],F,rcond=None)[0]
    return z[:p+1],z[p+1:]

def acceleration(t,R,v,history,ms,Delta,ds):
    """Solve mubar(Delta)*K=calF(Delta) for the current acceleration.

    K = Rddot + (1-Rdot^2)/R and mubar/(pi*fA^2)=CFT+log(ms*Delta).
    Since F_ret = K*log(ds)+C0+O(ds), subtracting K*log(ds) exposes C0.
    Then calF=C0+K*log(Delta/4).  Newton is deliberately explicit here even
    though this minimal n=0 equation is affine in the trial acceleration.
    """
    F=Fret(t,R,v,history,ds); L,C=uvfit(ds,F); mubar=CFT+np.log(ms*Delta)
    def equation(a):
        K=a+(1-v*v)/R
        # Fit the remaining power corrections after cancelling the known log.
        C0=np.polynomial.polynomial.polyfit(ds,F-K*np.log(ds),2)[0]
        return mubar*K-C0-K*np.log(Delta/4)
    a=newton(equation,-(1-v*v)/R); K=a+(1-v*v)/R
    C0=np.polynomial.polynomial.polyfit(ds,F-K*np.log(ds),2)[0]
    # Return the sampled integrals too: they are cheap to save and make every
    # UV extrapolation reconstructible after the run.
    return a,L[0],C0,K,F,F-K*np.log(ds)

def release_acceleration(t,R,history,ms,Delta,ds):
    """Remove the holding force while keeping the static retarded field."""
    F=Fret(t,R,0.,history,ds); L,_=uvfit(ds,F); Kheld=1/R
    Chist=np.polynomial.polynomial.polyfit(ds,F-Kheld*np.log(ds),2)[0]
    K=Chist/(CFT+np.log(ms*Delta)-np.log(Delta/4))
    return K-1/R,L[0],Chist,K,F,F-K*np.log(ds)

def postrelease_ds(t,R,release,R0,ds):
    """Shrink a cutoff pattern so every near endpoint lies after release."""
    u=t-release
    c=np.clip((R*R+R0*R0-u*u)/(2*R*R0),-1,1)
    boundary=R*np.arccos(c)
    return ds*min(1.,.8*boundary/ds[-1])

def solve(logms,dt=2.5e-3,tmax=1.05,Delta=.1,
          ds=DEFAULT_DS,R0=1.,max_steps=None,adaptive_ds=False):
    """Release a static loop and evolve it with a causal predictor-corrector."""
    ms=np.exp(logms)/R0; release=3*R0
    # Starting at t=R0 rather than a negative time is only a numerical
    # convenience: the Minkowski kernel depends on time differences.
    t=list(np.arange(release-2*R0,release+dt/2,dt)); R=[R0]*len(t)
    v=[0.]*len(t); a=[0.]*len(t); audit=[]
    # At 0- the external force holds the loop with a=0.  At 0+ the finite
    # retarded field is still static, but the holding force is absent; solve
    # this algebraic jump once before constructing the first dynamical point.
    h=(t,R,v,a)
    an,L0,C0,K,F,Fsub=release_acceleration(release,R0,h,ms,Delta,np.array(ds))
    tn=release+dt; Rn=R0+.5*dt*dt*an; vn=dt*an
    t.append(tn); R.append(Rn); v.append(vn); a.append(an)
    audit.append((tn-release,Rn,vn,an,K,L0,C0,*ds,*F,*Fsub))
    while t[-1]<release+tmax and (max_steps is None or len(audit)<max_steps):
        # Acceleration at the last accepted point uses only accepted history.
        h=(t,R,v,a); dsn=postrelease_ds(t[-1],R[-1],release,R0,ds) if adaptive_ds else ds
        an,L0,C0,K,F,Fsub=acceleration(t[-1],R[-1],v[-1],h,ms,Delta,dsn)
        # Predict the next position and velocity.
        tn=t[-1]+dt; Rn=R[-1]+dt*v[-1]+.5*dt*dt*an; vn=v[-1]+dt*an
        # Correct twice.  The force at tn still uses history only up to t[-1],
        # except for the provisional local segment needed by post-release ds.
        aguess=an
        for _ in range(2):
            hp=(t+[tn],R+[Rn],v+[vn],a+[aguess])
            dsp=postrelease_ds(tn,Rn,release,R0,ds) if adaptive_ds else ds
            ap,L0,C0,K,F,Fsub=acceleration(tn,Rn,vn,hp,ms,Delta,dsp)
            vn=v[-1]+.5*dt*(an+ap); Rn=R[-1]+.5*dt*(v[-1]+vn)
            if abs(ap-aguess)<1e-8: break
            aguess=.5*(aguess+ap)
        t.append(tn); R.append(Rn); v.append(vn); a.append(ap)
        # Save every raw integral and log-subtracted point.  This is enough to
        # reproduce the fit and identify which cutoff causes a bad timestep.
        audit.append((tn-release,Rn,vn,ap,K,L0,C0,*dsp,*F,*Fsub))
        if Rn<=.45 or abs(v[-1])>=1 or (max_steps and len(audit)>=max_steps): break
    return np.array([t,R,v,a],object),np.asarray(audit)

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logms',type=float,nargs='?',default=6.)
    parser.add_argument('--ds',type=float,nargs='+',default=DEFAULT_DS,
                        metavar='DELTA_SIGMA',
                        help='proper UV cutoffs used in the extrapolation')
    parser.add_argument('--tag',default='',
                        help='optional suffix for comparing cutoff windows')
    parser.add_argument('--dt',type=float,default=2.5e-3,
                        help='trajectory timestep (default: 0.0025)')
    parser.add_argument('--steps',type=int,default=None,
                        help='stop after this many post-release steps')
    parser.add_argument('--post-release-ds',action='store_true',
                        help='shrink cutoffs so their endpoints remain after release')
    args=parser.parse_args()
    ds=np.asarray(args.ds,float)
    if len(ds)<6 or np.any(ds<=0) or np.any(np.diff(ds)<=0):
        parser.error('--ds needs at least six positive, increasing values')
    if args.dt>ds[0]:
        parser.error('--dt must not exceed the smallest delta_sigma')
    L=args.logms
    if args.steps is not None and args.steps<1:
        parser.error('--steps must be positive')
    h,q=solve(L,dt=args.dt,ds=ds,max_steps=args.steps,
              adaptive_ds=args.post_release_ds)
    labels=[f'{x:g}' for x in ds]
    header=('t R v a K L0_free C0_fixed '
            +' '.join('ds'+str(i) for i in range(len(ds)))+' '
            +' '.join('Fret_ds'+x for x in labels)+' '
            +' '.join('Fsub_ds'+x for x in labels)
            +'\ndelta_sigma='+' '.join(labels)+f'; dt={args.dt:g}'
            +'\nFsub=Fret-K*log(ds); UV check: L0_free+K -> 0')
    suffix=('-'+args.tag) if args.tag else ''
    output=f'NGKR_minimal_L{L:g}{suffix}.txt'
    np.savetxt(output,q,header=header)
    print(f'L={L:g}: ds={labels}, {len(q)} steps, last R={q[-1,1]:.6g}, file={output}')
