"""Section 6 checks: lower end of the periodic spiking (approach to the middle equilibrium), cycle averages, stages at 0.15 V, readout crossings, recovery, equal-resistance example, build-up trace for the figure."""
import numpy as np
from scipy.optimize import brentq
from s6map import *
from s6calc1 import D,zeros
k=(g1+be)*g2/(g2+be)
def eqs(V):
    xs=np.r_[np.linspace(1e-5,.98,20001),1-np.logspace(-1.7,-7,8000)];f=k*xs*(al+1-xs)/mu*(1+Rc/Rd(xs))-V;i=np.nonzero(f[:-1]*f[1:]<0)[0]
    return [(x,x*be/(g2+be),V*Rc/(Rc+Rd(x))) for x in xs[i]]
print('effective decay',k,'ratio',600/k)
for V in (.0825,.083,.085,.09,.107):
    X=np.r_[np.arange(.60,.66,.002)];z,d=zeros(V,X);E=eqs(V)
    for q in z:
        tf,y,s=flight(q['x2'],V,rt=1e-10);xx=s.y[0]+s.y[1];m=E[1] if len(E)>1 else None
        dist=None if m is None else float(np.min(np.hypot(np.hypot(xx-m[0],s.y[1]-m[1]),(s.y[2]-m[2])/.1)))
        print('V',V,'x2*',round(q['x2'],5),'slope',round(q['slope'],3),'P ms',round(q['P']*1e3,2),'eq (x,x2,vg)',[tuple(round(float(u),4) for u in e) for e in E],'min dist to middle eq',dist,'xmin',xx.min())
# finer lower end
lo=None
for V in np.arange(.0818,.0832,.0001):
    z,d=zeros(float(V),np.arange(.630,.652,.0005));print('%.4f'%V,[(round(q['x2'],5),round(q['slope'],3),round(q['P']*1e3,2)) for q in z],'map defined from',None if not np.isfinite(d).any() else np.arange(.630,.652,.0005)[np.isfinite(d)][0],flush=True)
# averages
for V in (.12,.15,.2):
    z,_=zeros(V,np.r_[np.arange(.55,.73,.01),np.arange(.76,.82,.003)])
    for q in z: print('V',V,'P',q['P']*1e3,'x1 mean',q['x1m'],'x mean',q['xm'],'x2 mean',q['xm']-q['x1m'],'ratio x2/x1',(q['xm']-q['x1m'])/q['x1m'],'x2/x',1-q['x1m']/q['xm'],'contact us',q['tc']*1e6)
# crossings of the readout threshold
for V in (.2025,.203,.2031,.2035,.206,.2075,.2078,.208):
    z,_=zeros(V,np.arange(.78,.81,.003));print('V',V,[(round(q['vc'],6),round(q['vr'],6),round(q['P']*1e6,2)) for q in z])
print('recovery ms R_c C_g ln(v/0.2):',[(v,round(1e3*Rc*Cg*np.log(v/.2),3)) for v in (.2115,.25,.2975,.3165)],'leak time ms',Rc*Cg*1e3,'charging us',Ron*Cg*1e6)
print('decay over 1 ms: x1',np.exp(-(g1+be)*1e-3),'x2',np.exp(-g2*1e-3),'times ms',1e3/(g1+be),1e3/g2)
# build-up from zero at 0.15 V, full trace with contacts
V=.15;T=[];Y=[];t0=0.;y=np.zeros(3);c=[]
while t0<1.3:
    s=flight(0,V,y0=y,rt=1e-9,Tmax=2.)[2];T.append(t0+s.t);Y.append(s.y[:3]);t0+=s.t[-1];c.append(t0)
    tc,xn,vn,_=contact(s.y[1,-1],s.y[2,-1],V);n=40;tt=np.linspace(0,tc,n);tv=1/(1/(Ron*Cg)+1/(Rc*Cg));vi=V*Rc/(Rc+Ron)
    xb=be/(be+g2)+(s.y[1,-1]-be/(be+g2))*np.exp(-(be+g2)*tt);vb=vi+(s.y[2,-1]-vi)*np.exp(-tt/tv);T.append(t0+tt);Y.append(np.vstack([1-xb,xb,vb]));t0+=tc;y=np.array([1-xn-1e-12,xn,vn])
T=np.concatenate(T);Y=np.hstack(Y);np.savez('s6_build150.npz',t=T,y=Y,c=np.array(c));print('contacts',len(c),'first',c[0],'x2 at first contact',Y[1][np.searchsorted(T,c[0])],'intervals ms',np.round(np.diff(c)[:8]*1e3,2))
