"""Independent check of review claims on Section 5 and Box 2 (20 Dec 2026), equations typed from the manuscript."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from multiprocessing import Pool
G0=6.0785172e-3;gam=1721.49652;Cth=1e-16;Ta=300.;Ri=1.27e6;Rm=1.91e6;Tc=1070.;Re=300.;RL=1e3;C=1e-10
G=lambda T:G0*np.exp(-gam/T)
def eq_T(T,met=False):
    R=Rm if met else Ri;v=np.sqrt((T-Ta)/(R*G(T)));V=v*(1+Re*G(T));return V,V+RL*G(T)*v
def jac(T,met=False):
    R=Rm if met else Ri;g=G(T);gp=g*gam/T**2;V,Vin=eq_T(T,met);v=V/(1+Re*g)
    a11=gp*v/(1+Re*g);a12=g/(1+Re*g);b12=2*g*v/((1+Re*g)*Cth);b11=(v*v*gp*(1-Re*g)/(1+Re*g)-1/R)/Cth;c0=a11*b12-a12*b11
    return Vin,V,a11,a12,b11,b12,c0
def rhs(t,y,Vin,met):
    V,T=y;g=G(T);return [((Vin-V)/RL-g*V/(1+Re*g))/C,(g*V*V/(1+Re*g)**2-(T-Ta)/(Rm if met else Ri))/Cth]
def orbit(a):
    Vin,y0,n,meth=a;t=0;y=np.array(y0,float);met=y[1]>Tc;ups=[];vm=[1e9,-1e9];Tend=n*2e-7
    ev=lambda t,y,Vin,met:y[1]-Tc;ev.terminal=True
    Th=0
    while t<Tend:
        ev.direction=-1 if met else 1
        s=solve_ivp(rhs,(t,Tend),y,method=meth,args=(Vin,met),events=ev,rtol=1e-9,atol=[1e-10,1e-6],max_step=2e-9)
        if t>Tend*.8: vm=[min(vm[0],s.y[0].min()),max(vm[1],s.y[0].max())];Th=max(Th,s.y[1].max())
        t=s.t[-1];y=s.y[:,-1]
        if s.status!=1:break
        if not met: ups.append(t)
        met=not met
    u=np.array(ups);osc=len(u)>5 and u[-1]>Tend-1e-6
    return Vin,y0,osc,(np.diff(u)[-5:].mean()*1e9 if osc else None),vm,Th,y.tolist()
if __name__=='__main__':
    for T in (601.513,):
        Vin,V,a11,a12,b11,b12,c0=jac(T);tr=b11-(1/RL+a12)/C;det=(c0-b11/RL)/C;rd=-b11/c0
        print('Vin',Vin,'V',V,'CH pF',(1/RL+a12)/b11*1e12,'1/b11 ns',1e9/b11,'tau_el ns',1e9*C/(1/RL+a12),'tr',tr,'det',det,'det via rd',c0/C*(1+rd/RL),'rd',rd,'ReG',Re*G(T))
    tr=lambda T:(lambda q:q[4]-(1/RL+q[3])/C)(jac(T));Ts=np.linspace(320,1069,4000);s=[tr(T) for T in Ts]
    for i in range(len(Ts)-1):
        if s[i]*s[i+1]<0: Tq=brentq(tr,Ts[i],Ts[i+1]);print('Hopf T',Tq,'Vin',jac(Tq)[0],'det>0',jac(Tq)[6]-jac(Tq)[4]/RL>0)
    print('max core power at fixed V: ReG=1 needs T=',gam/np.log(G0*Re),'K (G0*Re=%.3f)'%(G0*Re),'G(Tc)Re',Re*G(Tc))
    # continuation of the stable orbit on both sides of the two Hopf points, start on the orbit
    r=orbit((1.2,(.9,300.),60,'Radau'));print('1.2 V period',r[3],r[4],r[5])
    jobs=[(V,(.95,1100.),150,'Radau') for V in (1.075,1.076,1.077,1.078,1.079,1.0795,1.08,1.085)]+[(V,(.9,1300.),150,'Radau') for V in (1.33,1.40,1.45,1.48,1.485)]
    # start at equilibrium slightly perturbed, above upper Hopf
    for V in (1.33,1.40,1.48):
        Teq=brentq(lambda T:eq_T(T)[1]-V,500,1069);jobs.append((V,(eq_T(Teq)[0]+1e-3,Teq),150,'Radau'))
    for V in (1.078,1.0795):
        Teq=brentq(lambda T:eq_T(T)[1]-V,320,640);jobs.append((V,(eq_T(Teq)[0]+1e-4,Teq),150,'Radau'))
    with Pool(6) as p:
        for r in p.imap(orbit,jobs): print('Vin %.4f start %s osc %s period %s Vrange %s Tmax %.0f end %s'%(r[0],tuple(round(q,3) for q in r[1]),r[2],r[3],[round(q,4) for q in r[4]],r[5],[round(q,4) for q in r[6]]),flush=True)
    # Box 2
    lD,eD,tr_,tw=1e-3,8.,.05,1e-3;j=tr_*lD*np.sinh(eD*1.5)*(1-np.exp(-tw/tr_));print('x_eq(1.5)',tr_*lD*np.sinh(12),'x_eq 1.0,1.3',tr_*lD*np.sinh(8),tr_*lD*np.sinh(10.4),'j',j)
    for tp in (2e-3,1e-2,5e-2):
        r=np.exp(-tp/tr_);d=j*np.exp(-(tp-tw)/tr_);X=lambda s:d*sum(int(c)*r**(3-k) for k,c in enumerate(s));al=sorted((X(format(n,'04b')),format(n,'04b')) for n in range(16));gap=min((al[k+1][0]-al[k][0],al[k][1],al[k+1][1]) for k in range(15))
        print(tp,'r',r,'delta',d,'1011',X('1011'),'1101',X('1101'),'diff',X('1011')-X('1101'),d*r*(1-r),'1001-0110',X('1001')-X('0110'),d*(1-r)*(1-r*r),'min gap',gap,'max',al[-1],'order',[q[1] for q in al])
