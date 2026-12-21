"""Data for the Section 6 figures: averaged drift of the residue for three inputs, the two stable oscillations at 0.155 V, frozen-residue cycles at 0.15 V."""
import numpy as np
from scipy.optimize import brentq
from s6map import *
from s6calc7f import frozen
out={}
for V in (.14,.155,.17):
    X=np.r_[np.arange(.56,.74,.01),np.arange(.74,.822,.003)];R=[(x,)+r for x,r in ((x,frozen(x,V)) for x in X) if r];R=np.array(R);d=be*R[:,1]-(be+g2)*R[:,0];out['drift_%g'%V]=np.c_[R[:,0],d,R[:,2]]
    z=[brentq(lambda x:be*frozen(x,V)[0]-(be+g2)*x,a,b,xtol=1e-8) for a,b,u,v in zip(R[:-1,0],R[1:,0],d[:-1],d[1:]) if u*v<0];out['zero_%g'%V]=np.array(z);print(V,'zeros',z,'drift range',d.min(),d.max(),flush=True)
def orbit(x2,V,T):
    tt=[];yy=[];t0=0.;y=None;x=x2
    tf,ye,s=flight(x,V,rt=1e-9);
    while t0<T:
        tf,ye,s=flight(x,V,rt=1e-9);tt.append(t0+s.t);yy.append(s.y[:3]);t0+=tf;tc,xn,vn,_=contact(ye[1],ye[2],V);tv=1/(1/(Ron*Cg)+1/(Rc*Cg));vi=V*Rc/(Rc+Ron);u=np.linspace(0,tc,25);v=vi+(ye[2]-vi)*np.exp(-u/tv);xb=np.linspace(ye[1],xn,25);tt.append(t0+u);yy.append(np.vstack([1-xb,xb,v]));t0+=tc;x=xn
    return np.concatenate(tt),np.hstack(yy)
for nme,x in (('spike',.6795),('small',.78978)):
    x=brentq(lambda q:step(q,.155)['x2']-q,x-2e-3,x+2e-3,xtol=1e-10);t,y=orbit(x,.155,.05);out['t_'+nme]=t;out['y_'+nme]=y
X=np.r_[np.arange(.4905,.80,.01),np.arange(.80,.888,.004)];out['frozen150']=np.array([(x,)+r for x,r in ((x,frozen(x,.15)) for x in X) if r])
np.savez('s6_figdata.npz',**out);print({k:np.shape(v) for k,v in out.items()})
