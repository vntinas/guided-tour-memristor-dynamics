"""Section 6, own analysis (20 Dec 2026). Under a constant input the channel is released from x=1 on a curve with one free variable,
x1=1-x2, vg=V-(al/mu)[g1(1-x2)+g2 x2]. The complete neuron therefore has an exact one-dimensional map x2 -> x2 at the next release.
Equations typed from the manuscript. Single process."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
mu,al,be,g1,g2,lam,Ron,Roff,Cg,Rc=300.,.01,20.,600.,5.,.2,1e6,1e12,1e-11,1e9
def Rd(x): return Ron*x+Roff*np.expm1((1-x)/lam)/np.expm1(1/lam)
def vrel(x2,V): return V-al/mu*(g1*(1-x2)+g2*x2)
def free(t,y,V):
    x=y[0]+y[1];E=(V-y[2])/(al+1-x) if V>y[2] else 0.
    return [-(g1+be)*y[0]+mu*E,-g2*y[1]+be*y[0],((V-y[2])/Rd(min(x,1.))-y[2]/Rc)/Cg,y[0],x]
def flight(x2,V,Tmax=1.,y0=None,rt=1e-9,dense=False):
    """from a release (or y0) to the next contact: (time, state with int x1, int x) or None"""
    y=np.array([1-x2-1e-12,x2,vrel(x2,V),0.,0.]) if y0 is None else np.r_[y0,0.,0.]
    hit=lambda t,y,V:y[0]+y[1]-1
    hit.terminal=True;hit.direction=1
    s=solve_ivp(free,(0,Tmax),y,method='LSODA',args=(V,),rtol=rt,atol=1e-12,events=hit,max_step=1e-3)
    return (s.t[-1],s.y[:,-1],s) if s.status==1 else (None,s.y[:,-1],s)
def contact(x2,v,V):
    """closed form on x=1 until release: duration, x2 and vg at release, int x1"""
    tv=1/(1/(Ron*Cg)+1/(Rc*Cg));vi=V*Rc/(Rc+Ron);k=be+g2;xi=be/k
    X=lambda t:xi+(x2-xi)*np.exp(-k*t);W=lambda t:vi+(v-vi)*np.exp(-t/tv);h=lambda t:W(t)-vrel(X(t),V)
    if h(0)>=0: return 0.,x2,v,0.
    t=1e-7
    while h(t)<0:
        t*=1.5
        if t>1: return None,X(t),W(t),0.
    t=brentq(h,0,t,xtol=1e-15);return t,X(t),W(t),t*(1-xi)-(x2-xi)*(1-np.exp(-k*t))/k
def step(x2,V,**k):
    tf,y,_=flight(x2,V,**k)
    if tf is None: return None
    tc,xn,vn,i1=contact(y[1],y[2],V);
    if tc is None: return None
    return dict(x2=xn,P=tf+tc,tc=tc,vc=y[2],vr=vn,x1m=(y[3]+i1)/(tf+tc),xm=(y[4]+tc)/(tf+tc))
if __name__=='__main__':
    for V in (.09,.107,.15,.1575,.159,.16,.161,.162,.17,.2,.206,.3):
        X=np.linspace(.3,.95,66);D=[step(x,V) for x in X]
        print('V',V,[None if d is None else round((d['x2']-x)*1e3,2) for x,d in zip(X,D)][::3],flush=True)
        P=[(round(x,2),None if d is None else round(d['P']*1e3,3)) for x,d in zip(X,D)][::6];print('   period ms',P)
