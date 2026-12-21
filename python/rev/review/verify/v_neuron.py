"""Independent check of review claims on Section 6 (integrated neuron, constant input), equations typed from the manuscript (20 Dec 2026)."""
import numpy as np, sys
from multiprocessing import Pool
from scipy.integrate import solve_ivp
mu,al,be,g1,g2,lam,Ron,Roff,Cg,Rc=300.,.01,20.,600.,5.,.2,1e6,1e12,1e-11,1e9
KZ=3.75e-4;RL=47e3;VDD=1.0;Vt=.2
def Rd(x): return Ron*x+Roff*np.expm1((1-x)/lam)/np.expm1(1/lam)
def free(t,y,V):
    x=y[0]+y[1];E=(V-y[2])/(al+abs(1-x)) if V>y[2] else 0.
    return [-(g1+be)*y[0]+mu*E,-g2*y[1]+be*y[0],((V-y[2])/Rd(min(x,1.))-y[2]/Rc)/Cg]
def bound(t,y,V): return [be*(1-y[0])-g2*y[0],((V-y[1])/Ron-y[1]/Rc)/Cg]
def h(x2,v,V): return mu*max(V-v,0)/al-g1*(1-x2)-g2*x2
def run(a):
    V,T,meth,rt=a; t=0.;y=np.zeros(3);mode=0;tail=T-.3;lo=1e9;hi=-1e9;xm=1e9;con=[];up=0;xs=[];prev=None
    eh=lambda t,y,V:y[0]+y[1]-1;eh.terminal=True;eh.direction=1
    eo=lambda t,y,V:h(y[0],y[1],V);eo.terminal=True;eo.direction=-1
    while t<T:
        if mode==0:
            s=solve_ivp(free,(t,T),y,method=meth,args=(V,),rtol=rt,atol=[1e-12,1e-12,1e-12],events=eh,max_step=2e-5 if t>tail else 2e-3);v=s.y[2];X=s.y[0]+s.y[1];yn=s.y[:,-1].copy()
        else:
            s=solve_ivp(bound,(t,T),[y[1],y[2]],method=meth,args=(V,),rtol=rt,atol=[1e-12,1e-12],events=eo,max_step=2e-5 if t>tail else 2e-3);v=s.y[1];X=np.ones(len(s.t));yn=np.array([1-s.y[0,-1],s.y[0,-1],s.y[1,-1]])
        m=s.t>=tail
        if m.any(): lo=min(lo,v[m].min());hi=max(hi,v[m].max());xm=min(xm,X[m].min());vv=v[m];up+=int(((vv[:-1]<=Vt)&(vv[1:]>Vt)).sum())
        t=s.t[-1];y=yn
        if s.status!=1:break
        if mode==0:
            y[0]=1-y[1]
            if h(y[1],y[2],V)>0: mode=1;con.append(t)
            else: y[0]-=1e-12
        else: mode=0;y[0]=1-y[1]-1e-13
    c=np.array([q for q in con if q>=tail]);P=np.diff(c).mean() if len(c)>3 else np.nan
    ov=max(hi-Vt,0);ID=KZ/2*ov**2
    return V,meth,rt,lo,hi,xm,P*1e6,up,ID*1e9,ID*RL*1e6,(con[0] if con else None)
if __name__=='__main__':
    jobs=[(v,3.,'LSODA',1e-9) for v in (.15,.1575,.17,.2,.203,.2041,.2043,.205,.206,.207,.2077,.2079,.21,.25,.3,.45)]+[(.206,3.,'Radau',1e-9),(.206,3.,'LSODA',1e-11)]
    with Pool(6) as p:
        for r in p.imap(run,jobs): print('V=%.4f %s %g vmin %.6f vmax %.6f xmin %.4f period_us %.3f upcross(0.3s) %d ID_nA %.3f drop_uV %.2f first %s'%r,flush=True)
    print('decay per ms',np.exp(-.62),np.exp(-.005),'t_rec ms for vmax .2975..:',[1e3*Rc*Cg*np.log(q/.2) for q in (.2975,.3,.3165)])
    # characteristic polynomial at the Hopf next to the lower saddle-node
    xs=np.linspace(.9,.9999,200001);k=(g1+be)*g2/(g2+be);R=Rd(xs);V=k*xs*(al+1-xs)/mu*(1+Rc/R);i=np.argmin(V);print('lower SN V',V[i],'x',xs[i])
    def J(x):
        V_=k*x*(al+1-x)/mu*(1+Rc/Rd(x));v=Rc/(Rc+Rd(x))*V_;x1=g2*x/(g2+be);y0=np.array([x1,x-x1,v]);M=np.zeros((3,3))
        for j in range(3):
            d=np.zeros(3);d[j]=1e-7;M[:,j]=(np.array(free(0,y0+d,V_))-np.array(free(0,y0-d,V_)))/2e-7
        return V_,M
    for x in (xs[i]-3e-4,xs[i],xs[i]+3e-4): V_,M=J(x);print('x',x,'V',V_,'eig',np.linalg.eigvals(M))
