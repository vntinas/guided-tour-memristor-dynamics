"""Periodic orbits of the integrated neuron under a constant input (fixed points of the release map), with periods and gate-voltage extrema of the complete cycle, stable and unstable. Data for the Section 6 figures."""
import numpy as np
from scipy.optimize import brentq,minimize_scalar
from s6map import *
from s6calc1 import D
def cyc(x2,V):
    tf,y,s=flight(x2,V,rt=1e-9,Tmax=3.);tc,xn,vn,i1=contact(y[1],y[2],V);return (V,x2,tf+tc,s.y[2].min(),max(s.y[2].max(),vn),(s.y[0]+s.y[1]).min(),tc)
def track(Vs,br):
    out=[]
    for V in Vs:
        lo,hi=br(V)
        try: x=brentq(D,lo,hi,args=(V,),xtol=1e-10)
        except Exception as e: print('skip',V,e);continue
        out.append(cyc(x,V))
    return np.array(out)
mn=lambda V:minimize_scalar(D,bounds=(.69,.755),args=(V,),method='bounded',options=dict(xatol=1e-6)).x
mx=lambda V:minimize_scalar(lambda x:-D(x,V),bounds=(.755,.80),method='bounded',options=dict(xatol=1e-6)).x
V1=np.r_[.0825,.0826,.0828,.083,.0835,.084,.085,.086,.088,.09,.0925,.095,.0975,.1,.103,.107,.11,.115,.12,.125,.13,.135,.14,.145]
def br1(V):
    lo=.605
    if V<.0875:
        a,b=.60,.66
        for _ in range(30):
            m=(a+b)/2
            if flight(m,V,Tmax=3.)[0] is None: a=m
            else: b=m
        lo=b+1e-7
    return lo,(.6615 if V<.146 else mn(V))
A=track(V1,br1);V2=np.r_[.1475,.15,.1525,.155,.1565,.1575,.158,.1584,.1586,.1588,.15885];A=np.vstack([A,track(V2,lambda V:(.64,mn(V)))])
U=track(np.r_[.1490,.1492,.1495,.15,.151,.1525,.154,.1555,.157,.158,.1584,.1587,.15885],lambda V:(mn(V),mx(V)))
B=track(np.r_[.1489,.149,.1492,.1495,.15,.151,.1525,.155,.1575,.16,.1625,.165,.17,.175,.18,.19,.2,.22,.24,.26,.28,.3,.32,.34,.36,.38,.4,.42,.44,.46,.47,.475],lambda V:(mx(V),.805))
np.savez('s6_branch.npz',spike=A,unstable=U,small=B)
for n_,Q in (('spike',A),('unstable',U),('small',B)):
    print(n_)
    for q in Q: print('  V %.5f x2 %.5f P %.4f ms rate %.2f Hz vg %.5f-%.5f swing %.2f mV xmin %.4f contact %.2f us'%(q[0],q[1],q[2]*1e3,1/q[2],q[3],q[4],(q[4]-q[3])*1e3,q[5],q[6]*1e6))
