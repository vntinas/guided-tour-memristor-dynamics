import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import v_neuron as n
V=.15
def frozen(x2,V=V,tot=None):
    """periodic cycle of (x1,vg) at fixed x2: returns mean x, period"""
    f=lambda t,y:[-(n.g1+n.be)*y[0]+n.mu*((V-y[1])/(n.al+1-y[0]-x2) if V>y[1] else 0),((V-y[1])/n.Rd(min(y[0]+x2,1.))-y[1]/n.Rc)/n.Cg,y[0]+x2]
    h=lambda v:n.mu*(V-v)/n.al-(n.g1+n.be)*(1-x2)
    vr=V-n.al/n.mu*(n.g1+n.be)*(1-x2)
    e=lambda t,y:y[0]+x2-1;e.terminal=True;e.direction=1
    s=solve_ivp(f,(0,2.),[1-x2-1e-12,vr,0.],method='LSODA',rtol=1e-9,atol=1e-12,events=e,max_step=1e-3)
    if s.status!=1: return None
    tv=1/(1/(n.Ron*n.Cg)+1/(n.Rc*n.Cg));vi=V*n.Rc/(n.Rc+n.Ron);v0=s.y[1,-1];tc=tv*np.log((vi-v0)/(vi-vr))
    P=s.t[-1]+tc;return (s.y[2,-1]+tc)/P,P,v0,vr,(s.y[0]+x2).min()
