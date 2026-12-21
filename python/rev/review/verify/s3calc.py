"""Pulse programming of the 1T1R cell, independent calculation from the JART equations (v_jart.py). Single process."""
import io,contextlib,os,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()): import v_jart as j
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
F=lambda U,Vg,x: j.f(U-j.d_of(U,Vg,x),x)
class Flow:
    cache={}
    def __new__(c,U,Vg,n=1801):
        k=(round(U,6),round(Vg,6))
        if k in c.cache: return c.cache[k]
        o=super().__new__(c); s=np.linspace(.04,.65,n); r=np.array([F(U,Vg,a) for a in s]); o.sg=np.sign(r[n//2]); lp=PchipInterpolator(s,np.log(np.abs(r))); o.rate=lambda x,lp=lp,sg=o.sg: sg*np.exp(lp(x))
        fine=np.linspace(.04,.65,24401); ip=PchipInterpolator(fine,1/o.rate(fine)); o.T=ip.antiderivative(); c.cache[k]=o; return o
    def map(o,x,tau):
        t=o.T(x)+tau; a,b=(x,.65) if o.sg>0 else (.04,x)
        g=lambda y:float(o.T(y)-t); return x if g(a)*g(b)>0 and abs(g(a if o.sg>0 else b))<1e-18 else brentq(g,a,b,xtol=1e-15)
    def time(o,a,b): return float(o.T(b)-o.T(a))
h=lambda x: j.I(.2-j.d_of(.2,.6,x),x)
Istar=h(.35); xm=brentq(lambda x:h(x)-.98*Istar,.2,.5); xp=brentq(lambda x:h(x)-1.02*Istar,.2,.5)
W=5e-6; R=1e-6
def seq(x0,gate,stop=None,nmax=80,tol=.02,U=.7,read=True):
    x=x0; out=[]; rd=Flow(.2,.6)
    for n in range(1,nmax+1):
        x=Flow(U,gate(n)).map(x,W)
        if read: x=x+float(rd.rate(x))*R
        y=h(x); out.append((x,y,y/Istar-1))
        if stop is None and y>=(1-tol)*Istar: break
        if stop and n==stop: break
    return out
step=lambda n:min(.5+.01*(n-1),.6); same=lambda n:.6; coarse=lambda n:min(.5+.05*(n-1),.8)
if __name__=='__main__':
    print('I*',Istar*1e6,'band',xm,xp,'width',xp-xm)
    f=Flow(.7,.6); P=lambda x:f.map(x,W); X=np.linspace(.05,.45,401); inc=np.array([P(x)-x for x in X]); k=inc.argmax(); print('max incr',X[k],inc[k]); sens=lambda x:float(f.rate(P(x))/f.rate(x)); print('sens=1',brentq(lambda x:sens(x)-1,.12,.17),'min sens',min((sens(x),x) for x in X[:300]))
    print('end states',[(a,round(P(a),4),round(sens(a),3)) for a in (.06,.1,.14,.18,.2,.22,.26,.3,.34,.4)])
    xf=P(.1); print('F at end from .1',xf,float(f.rate(xf)),'dx for 1% of tau',float(f.rate(xf))*5e-8)
    for nm,g,st in (('identical',same,20),('stepped',step,27),('verify',step,None),('coarse',coarse,None)):
        for x0 in (.06,.1,.14):
            s=seq(x0,g,st); print(nm,x0,'n',len(s),'x',round(s[-1][0],5),'err %%%.3f'%(100*s[-1][2]),'I %.3f'%(s[-1][1]*1e6))
    for x0 in (.06,.1,.14):
        print('tol 1%',x0,len(seq(x0,step,None,tol=.01)),'fixed27 err',seq(x0,step,27)[-1][2])
    for g in (.5,.55,.6,.65):
        q=Flow(.7,g); print('Vg',g,'increment at x- in bands',(q.map(xm,W)-xm)/(xp-xm))
    s=seq(.1,coarse,4); print('coarse states',[round(a[0],4) for a in s])
    for Ud in (.2,.3,.4):
        q=Flow(Ud,.6); xl=seq(.1,step)[-1][0]; print('Ud',Ud,'tb from .35',q.time(.35,xp),'from verify end',xl,q.time(xl,xp),'from x-',q.time(xm,xp))
