"""Section 5, own calculations (20 Dec 2026). Single process. Equations typed from the manuscript, step law unless stated.
1 cycle at 1.2 V with stages, 2 peak temperature and period against bias, 3 transverse multipliers of the in-phase orbit
(variational equation with C+2Cc and saltation), 4 nontrivial multiplier of the single cell, 5 threshold amplitude above H2."""
import numpy as np, sys
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from v_nbo2 import G0,gam,Cth,Ta,Ri,Rm,Tc,Re,RL,C,G,eq_T
Cc=1e-11
def f(y,Vin,met,C1=C):
    V,T=y[:2];g=G(T);return np.array([((Vin-V)/RL-g*V/(1+Re*g))/C1,(g*V*V/(1+Re*g)**2-(T-Ta)/(Rm if met else Ri))/Cth])
def J(y,met,C1):
    V,T=y[:2];g=G(T);gp=g*gam/T**2;d=1+Re*g
    return np.array([[-(1/RL+g/d)/C1,-gp*V/d**2/C1],[2*g*V/d**2/Cth,(gp*V*V*(1-Re*g)/d**3-1/(Rm if met else Ri))/Cth]])
def arcs(y,Vin,met,n,C1=C,Cv=None,dense=False):
    """integrate until n upward crossings; with Cv also the variational matrix with capacitance Cv in its voltage row."""
    t=0.;ups=[];seg=[];M=np.eye(2) if Cv else None
    def rhs(t,z):
        d=f(z,Vin,met,C1)
        return d if Cv is None else np.r_[d,(J(z,met,Cv)@z[2:].reshape(2,2)).ravel()]
    ev=lambda t,z:z[1]-Tc
    ev.terminal=True;y=np.array(y,float)
    while len(ups)<n:
        ev.direction=-1 if met else 1
        z0=y if Cv is None else np.r_[y,np.eye(2).ravel()]
        s=solve_ivp(rhs,(t,t+5e-7),z0,method='Radau',events=ev,rtol=1e-10,atol=1e-13 if Cv is None else np.r_[1e-12,1e-9,1e-12,1e-12,1e-9,1e-9],max_step=1e-9)
        seg.append((s.t,s.y[:2],met))
        if s.status!=1: return ups,seg,y,M
        t=s.t[-1];y=s.y[:2,-1].copy()
        if Cv is not None:
            M=s.y[2:,-1].reshape(2,2)@M;fm=f(y,Vin,met,Cv);fp=f(y,Vin,not met,Cv)
            # crossing of each cell by its own temperature: only the temperature row jumps. The rates of V on the orbit use C1, but V is continuous
            S=np.eye(2);S[1,1]=fp[1]/fm[1];S[0,1]=0.;M=S@M
        if not met: ups.append(t)
        met=not met
    return ups,seg,y,M
if __name__=='__main__':
    Vin=1.2;u,_,y,_=arcs((.9,300.),Vin,False,12);print('period ns',np.diff(u)[-3:]*1e9,'V at upward crossing',y)
    u,seg,y2,M=arcs(y,Vin,True,1,C,C);P=u[0];t=np.concatenate([s[0] for s in seg]);V=np.concatenate([s[1][0] for s in seg]);T=np.concatenate([s[1][1] for s in seg])
    print('P',P*1e9,'hot phase ns',seg[0][0][-1]*1e9,'Tmax',T.max(),'at ns',t[T.argmax()]*1e9,'Tmin',T.min(),'V min',V.min(),'at',t[V.argmin()]*1e9,'V max',V.max(),'at',t[V.argmax()]*1e9)
    g=G(T);i=g*V/(1+Re*g);print('device current max mA',i.max()*1e3,'min uA',i.min()*1e6,'V at downward crossing',seg[0][1][0][-1]);np.savez('s5_cycle.npz',t=t,V=V,T=T,i=i,P=P)
    for lev in (350,400,500,600,800,1000):
        k=np.where((T[:-1]<lev)&(T[1:]>=lev))[0];print('last upward passage of',lev,'K at',t[k[-1]]*1e9 if len(k) else None,'V',V[k[-1]] if len(k) else None)
    print('single cell multipliers',np.linalg.eigvals(M),'ln',np.log(abs(np.linalg.eigvals(M))))
    u,seg,y2,M=arcs(y,Vin,True,1,C,C+2*Cc);print('in-phase transverse multipliers of the pair',np.linalg.eigvals(M))
    for r in (.01,.02,.05,.1,.2,.5):
        u,seg,y2,M=arcs(y,Vin,True,1,C,C*(1+2*r));print('Cc/C',r,np.sort(np.linalg.eigvals(M).real)[::-1])
    for V0 in (1.085,1.1,1.15,1.2,1.25,1.3,1.35,1.4,1.45,1.485):
        u,seg,y,_=arcs((.95,1100.) if V0<1.3 else (.9,1300.),V0,True,14);Th=max(s[1][1].max() for s in seg[-4:]);print('Vin',V0,'period',np.diff(u)[-1:]*1e9 if len(u)>1 else None,'Tmax',Th,flush=True)
