"""Fixed points of the release map against the input, their slopes and periods; saddle-node values; lower end of the spiking."""
import numpy as np, json
from scipy.optimize import brentq, minimize_scalar
from s6map import step
D=lambda x,V:(lambda r:np.nan if r is None else r['x2']-x)(step(x,V,rt=1e-10))
def zeros(V,X):
    d=np.array([D(x,V) for x in X]);z=[]
    for a,b,u,v in zip(X[:-1],X[1:],d[:-1],d[1:]):
        if np.isfinite(u*v) and u*v<0:
            x=brentq(D,a,b,args=(V,),xtol=1e-9);e=2e-5;s=1+(D(x+e,V)-D(x-e,V))/(2*e);r=step(x,V,rt=1e-10);z.append(dict(V=V,x2=x,slope=s,P=r['P'],tc=r['tc'],vc=r['vc'],vr=r['vr'],x1m=r['x1m'],xm=r['xm']))
    return z,d
if __name__=='__main__':
    out=[]
    for V in np.r_[.0822,.0824,.0825,.0826,.083,.084,.085,.0875,.09,.095,.1,.105,.107,.11,.115,.12,.125,.13,.135,.14,.145,.148,.149,.1495,.15,.151,.1525,.155,.1575,.158,.1585,.159,.16,.162,.165,.17,.18,.19,.2,.203,.206,.2078,.22,.25,.3,.35,.4,.45,.48]:
        X=np.r_[np.arange(.50,.74,.01),np.arange(.74,.83,.003)]
        z,d=zeros(float(V),X);out+=z;print('%.4f'%V,[(round(q['x2'],5),round(q['slope'],4),'P ms %.4f'%(q['P']*1e3),'vg %.4f-%.4f'%(q['vc'],q['vr'])) for q in z],flush=True)
    json.dump(out,open('s6_fixed.json','w'))
    # saddle-nodes of cycles: extremum of D equal to zero
    mn=lambda V:minimize_scalar(D,bounds=(.69,.755),args=(V,),method='bounded',options=dict(xatol=1e-6))
    Vb=brentq(lambda V:mn(V).fun,.157,.16,xtol=1e-7);print('large cycle disappears at',Vb,'x2',mn(Vb).x)
    mx=lambda V:minimize_scalar(lambda x:-D(x,V),bounds=(.755,.80),method='bounded',options=dict(xatol=1e-6))
    Va=brentq(lambda V:mx(V).fun,.14,.152,xtol=1e-7);print('small cycle appears at',Va,'x2',mx(Va).x)
