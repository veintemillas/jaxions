#!/usr/bin/env python3
"""Small implicit, directly renormalised NG+KR circular-loop solver."""
import argparse
import numpy as np
from scipy.optimize import brentq, newton

CFT=0.034668629153333574
LOG4=np.log(4.)
XG,WG=np.polynomial.legendre.leggauss(10)

def kernel(to,Ro,vo,tr,Rr,vr,ar):
    """Unrenormalised retarded radial-force integrand."""
    u=to-tr; P=2*u*Rr+vr*(Rr*Rr+u*u-Ro*Ro)
    X=np.abs(1-(Rr*Rr+Ro*Ro-u*u)**2/(4*Rr*Rr*Ro*Ro))
    B=-vr*(-u*u-Rr*Rr+Ro*Ro-2*u*Rr*vr)*P+2*u*Rr*Rr*ar*P
    B-=Rr*(u*u+Rr*Rr-Ro*Ro+2*u*Rr*vr)*(2*Rr*(vr*vr-1)+ar*(Rr*Rr+u*u-Ro*Ro))
    return -2*(1-vo*vo)**1.5*B/(Rr*Ro*np.sqrt(X)*P*P)

def trial_segment(tn,Rn,vn,an,h,astar):
    """R,v,a on the last step, assuming acceleration is linear in time."""
    def state(t):
        s=np.asarray(t)-tn; da=(astar-an)/h
        return (Rn+vn*s+an*s*s/2+da*s**3/6,
                vn+an*s+da*s*s/2, an+da*s)
    return state(*[tn+h])[0],state(*[tn+h])[1],state

def finite_force(to,Ro,vo,K,history,last_state,Delta):
    """Integrate h+K/u for u<Delta; return calF=integral-K log(4)."""
    th,Rh,vh,ah=map(np.asarray,history); tn=th[-1]
    def state(x):
        x=np.asarray(x); old=x<=tn
        r=np.empty_like(x,dtype=float); v=r.copy(); a=r.copy()
        r[old]=np.interp(x[old],th,Rh); v[old]=np.interp(x[old],th,vh)
        a[old]=np.interp(x[old],th,ah)
        if np.any(~old): r[~old],v[~old],a[~old]=last_state(x[~old])
        return r,v,a
    far=lambda x: to-x-Ro-state(np.atleast_1d(x))[0][0]
    y=np.array([far(x) for x in th]); j=np.flatnonzero(y[:-1]*y[1:]<=0)[-1]
    ti=brentq(far,th[j],th[j+1]) if y[j] else th[j]
    # Split at every stored point, the beginning of the trial step, and u=Delta.
    cuts=np.r_[ti,th[(th>ti)&(th<to)],to]
    if ti<to-Delta<to: cuts=np.r_[cuts,to-Delta]
    cuts=np.unique(np.sort(cuts)); s=np.sqrt(cuts-ti)
    lo,hi=s[:-1],s[1:]; mid=(lo+hi)/2; half=(hi-lo)/2
    q=mid[:,None]+half[:,None]*XG; tr=ti+q*q
    rr,vv,aa=state(tr); u=to-tr
    val=kernel(to,Ro,vo,tr,rr,vv,aa)+K/u*(u<Delta)
    integral=np.sum(half[:,None]*WG*(2*q*val))
    return integral-K*LOG4

def step(history,h,ms,Delta,Fext=0.):
    """Implicitly solve one step; the trial acceleration enters its own RHS."""
    t,R,v,a=history; tn,Rn,vn,an=t[-1],R[-1],v[-1],a[-1]
    mubar=CFT+np.log(ms*Delta)
    def evaluate(astar):
        Rs,vs,path=trial_segment(tn,Rn,vn,an,h,astar)
        K=astar+(1-vs*vs)/Rs
        if abs(vs)>=1:
            return dict(R=Rs,v=vs,a=astar,K=K,F=np.nan,Fext=Fext,
                        muK=mubar*K,res=np.nan)
        F=finite_force(tn+h,Rs,vs,K,history,path,Delta)
        return dict(R=Rs,v=vs,a=astar,K=K,F=F,Fext=Fext,
                    muK=mubar*K,res=mubar*K-F-Fext)
    span=max(20.,2*abs(an)+10.)
    for _ in range(6):
        grid=np.linspace(-span,span,81); scan=[evaluate(x) for x in grid]
        fg=np.array([q['res'] for q in scan]); finite=np.isfinite(fg)
        cross=np.flatnonzero(finite[:-1]&finite[1:]&(fg[:-1]*fg[1:]<0))
        if len(cross): break
        span*=2
    if not len(cross):
        good=fg[finite]
        raise RuntimeError('no physical acceleration root; residual range '
                           f'{good.min():.3g}..{good.max():.3g}, scan span={span/2:g}')
    target=an if an else -1.
    j=cross[np.argmin(abs(grid[cross]-target))]
    astar=brentq(lambda x:evaluate(x)['res'],grid[j],grid[j+1],xtol=1e-10)
    cache=evaluate(astar)
    table=np.array([[q[k] for k in ('a','R','v','K','F','Fext','muK','res')] for q in scan])
    return tn+h,cache,table

def solve(logms,dt=.0025,steps=400,Delta=.1,R0=1.,release_n=0.):
    ms=np.exp(logms)/R0; release=3*R0
    t=list(np.arange(release-2*R0,release+dt/2,dt)); R=[R0]*len(t)
    v=[0.]*len(t); a=[0.]*len(t); out=[]; scans=[]
    # The same renormalised equation determines the force that held the
    # initially static loop.  A finite release_n removes it over release_n/ms.
    static=lambda x:(np.ones_like(np.asarray(x))*R0,
                     np.zeros_like(np.asarray(x)),np.zeros_like(np.asarray(x)))
    Fstatic=finite_force(release+dt,R0,0.,1/R0,(t,R,v,a),static,Delta)
    Fhold=(CFT+np.log(ms*Delta))/R0-Fstatic
    release_time=release_n/ms
    for i in range(steps):
        tau=(i+1)*dt
        Fext=Fhold*max(1.-tau/release_time,0.) if release_time>0 else 0.
        try: tn,q,scan=step((t,R,v,a),dt,ms,Delta,Fext)
        except RuntimeError as error:
            print(f'STOP at step {i+1}: {error}')
            break
        t.append(tn); R.append(q['R']); v.append(q['v']); a.append(q['a'])
        out.append((tn-release,q['R'],q['v'],q['a'],q['K'],q['F'],q['Fext'],q['res']))
        scans.append(np.c_[np.full(len(scan),i+1),np.full(len(scan),tn-release),scan])
        if q['R']<.45 or abs(q['v'])>=.98: break
    return np.asarray(out),np.vstack(scans) if scans else np.empty((0,10)),Fhold,release_time

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('logms',type=float,nargs='?',default=6.)
    p.add_argument('--dt',type=float,default=.0025)
    p.add_argument('--steps',type=int,default=20)
    p.add_argument('--Delta',type=float,default=.1)
    p.add_argument('--release-n',type=float,default=0.,
                   help='linearly remove the holding force over n/ms (0: instant)')
    p.add_argument('--tag',default='')
    p.add_argument('--save-scans',action='store_true',help='save G(a) scan at every step')
    z=p.parse_args(); q,scans,Fhold,trel=solve(z.logms,z.dt,z.steps,z.Delta,
                                              release_n=z.release_n)
    suffix=('-'+z.tag) if z.tag else ''
    name=f'NGKR_implicit_L{z.logms:g}{suffix}.txt'
    meta=f'Fhold={Fhold:.16g} release_time={trel:.16g} release_n={z.release_n:g}'
    np.savetxt(name,q,header=meta+'\nt R v a K Ffinite Fexternal EOM_residual')
    if z.save_scans:
        scan_name=name.replace('.txt','-residual-scans.txt')
        np.savetxt(scan_name,scans,
                   header=meta+'\nstep t a_trial R_trial v_trial K_trial Ffinite Fexternal muK G')
        print('diagnostic scans:',scan_name)
    print(f'{len(q)} steps; last R={q[-1,1]:.8g}; max residual={abs(q[:,-1]).max():.3g}; {name}')
