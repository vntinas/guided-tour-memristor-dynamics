"""Independent check of review claims on Sections 2-4, JART equations typed from Appendix A of the manuscript (20 Dec 2026)."""
import numpy as np, json
from scipy.optimize import brentq, minimize_scalar
from scipy.integrate import quad, solve_ivp
kB=1.3807e-23; e=1.602e-19; z=2; a=0.25e-9; nu=2e13; W=1.35*1.602e-19; rf=45e-9; A=np.pi*rf**2; ld=0.4e-9; lc=3e-9; T0=293.
Nmin=0.008e26; Nmax=20e26; Nref=0.004e26; Npl=Nmax; mue=4e-6; R0=719.2437; ai=3.92e-3; Rthi=90471.47; RthS=15.72e6
L=np.log(Nmax/Nmin)
S=lambda m1,m2,m3,m4,u: m1+(m2-m1)/(1+np.exp((u-m3)/m4))
def IJ(V,N):
    u=V; l=np.log(N/Nref)
    if V<0:
        p1=1.183*(-0.0027034*u-0.0000045379*u*u)/(1+0.99115*u+0.44093*u*u); p2=-2595.5; p3=6.8845-0.58995*u; p4=2589+2.9537*np.exp(0.54031*u)
        p5=0.00064705*u+0.000051529*u*u; p6=1; p7=0.11708; p8=1; p9=S(3.9052,9.613,-0.45637,1.431,u); p10=S(0.46925,3.4731,-1.1871,0.56947,u); p11=1/S(10.667,0.12812,0.74414,0.42381,u)
    else:
        p1=0;p2=0;p3=0;p4=1;p5=0.0013769*(1-np.exp(-0.081819*u)); p6=0.19687-0.021833*u; p7=-97.606+7.825*u+99.296*np.exp(-0.071092*u)
        p8=0.11713+0.08137*u; p9=0; p10=0.97733+0.035214*u+0.012856*u*u; p11=0.94207+0.038953*u+0.023436*u*u
    return p1*(p2*(np.exp((l-p3)/p4)-1)+(l-p3))+p5/(p6+p7*(p8*np.exp(l-p9))**(-p10))**(1/p11)
Nx=lambda x: Nmin*np.exp(L*x)
def I(v,x): return -IJ(-v,Nx(x)) if v!=0 else 0.0
def f(v,x,full=False):
    if v==0: return 0.0
    V=-v; N=Nx(x); i=IJ(V,N); Ri=650+R0*(1+R0*ai*i*i*Rthi); Rd=ld/(N*z*e*mue*A)
    E=i*Rd/ld if V<0 else (V-i*Ri)/lc
    Rth=RthS if V<0 else 0.27*RthS
    T=T0+i*(V-i*Ri)*Rth; g=z*e*E*a/(np.pi*W); s=np.sqrt(1-g*g)+g*np.arcsin(g)
    dm=W*(s-np.pi*g/2); dp=W*(s+np.pi*g/2); Wb=1-(N/Nmax)**10 if V<0 else 1-(Nmin/N)**10
    Iion=z*e*A*a*nu*(Npl+N)/2*(np.exp(-dm/(kB*T))-np.exp(-dp/(kB*T)))*Wb
    r=-Iion/(z*e*A*ld)/(N*L)
    return (r,T) if full else r
K=3.75e-4; Vth=0.22
def Tch(Vg,d):
    vo=Vg-Vth-min(d,0)
    if vo<=0: return 0.0
    return np.sign(d)*(K*(2*vo-abs(d))*abs(d) if abs(d)<vo else K*vo*vo)
def d_of(U,Vg,x): return brentq(lambda d: I(U-d,x)-Tch(Vg,d),min(0,U),max(0,U),xtol=1e-15)
def vR(U,Rs,x): return brentq(lambda v: v+Rs*I(v,x)-U,0,U,xtol=1e-15)
out={}
print('I at HRS bound R(0.1),R(-0.1) kOhm', 0.1/I(0.1,0)/1e3, -0.1/I(-0.1,0)/1e3)
for x in (0.5,):
    v=vR(0.7,5e3,x); d=d_of(0.7,0.6,x)
    print('x=0.5: iso',f(0.7,x),I(0.7,x)*1e6,'| R',v,f(v,x),I(v,x)*1e6,'| 1T1R',0.7-d,f(0.7-d,x),I(0.7-d,x)*1e6)
FR=lambda x: f(vR(0.7,5e3,x),x); FT=lambda x: f(0.7-d_of(0.7,0.6,x),x)
# feedback derivative
x=0.4;h=1e-5; v=vR(0.7,5e3,x)
Ix=(I(v,x+h)-I(v,x-h))/(2*h); Iv=(I(v+h,x)-I(v-h,x))/(2*h); fx=(f(v,x+h)-f(v,x-h))/(2*h); fv=(f(v+h,x)-f(v-h,x))/(2*h)
print('dF_R/dx chain',fx-fv*5e3*Ix/(1+5e3*Iv),'numeric',(FR(x+h)-FR(x-h))/(2*h))
# settling states
for nm,F in (('R',FR),('T',FT)):
    xs=brentq(lambda x: np.log(F(x)/1e-3),0.35,0.9); ts=quad(lambda x:1/F(x),0.1,xs,limit=400,points=[0.15,0.2,0.3,xs-0.01])[0]
    hrd=lambda x: I(0.2-d_of(0.2,0.6,x),x)
    dlnh=(np.log(hrd(xs+1e-4))-np.log(hrd(xs-1e-4)))/2e-4; dlnR=-(np.log(I(0.1,xs+1e-4))-np.log(I(0.1,xs-1e-4)))/2e-4
    print(nm,'xs',xs,'ts',ts,'rel change of read current for dx=1e-5 (1T1R read)',dlnh*1e-5,'of R at 0.1 V',dlnR*1e-5)
# final x after 10 ms etc from t
def end(F,x0,tau):
    s=solve_ivp(lambda t,y:[F(min(max(y[0],1e-9),1-1e-12))],(0,tau),[x0],method='LSODA',rtol=1e-10,atol=1e-12); return s.y[0,-1]
g=FT
r=minimize_scalar(lambda x:-np.log(g(x)),bounds=(0.15,0.35),method='bounded'); print('rate max x',r.x,g(r.x))
Phi=lambda x,tau=5e-6: end(g,x,tau)
sens=lambda x: g(Phi(x))/g(x)
xb=brentq(lambda x:sens(x)-1,0.1,0.2); ri=minimize_scalar(lambda x:-(Phi(x)-x),bounds=(0.08,0.3),method='bounded',options=dict(xatol=1e-6))
print('sens=1 at',xb,'max increment at',ri.x,'increment',-ri.fun,'Phi there',Phi(ri.x),'| increments 0.06,0.1,0.2,0.3,0.34:',[round(Phi(q)-q,5) for q in (0.06,0.1,0.2,0.3,0.34)],'Phi(0.2)',Phi(0.2),'min sens',min((sens(q),q) for q in np.linspace(0.2,0.26,13)))
# read disturb
hrd=lambda x: I(0.2-d_of(0.2,0.6,x),x); It=hrd(0.35); xp=brentq(lambda x:hrd(x)-1.02*It,0.35,0.4); xm=brentq(lambda x:hrd(x)-0.98*It,0.3,0.35)
grd=lambda x: f(0.2-d_of(0.2,0.6,x),x); tb=lambda x0: quad(lambda x:1/grd(x),x0,xp)[0]
print('I*',It*1e6,'band',xm,xp,'tb',tb(0.35),'tb from lower edge',tb(xm),'tb from WV stop -1.9% state',tb(brentq(lambda x:hrd(x)-0.981*It,0.3,0.35)),'dtb/dx0 num',(tb(0.3505)-tb(0.3495))/1e-3,'-1/g',-1/grd(0.35))
v=0.2-d_of(0.2,0.6,0.35);d=0.2-v;hh=1e-6
Ix=(I(v,0.35+hh)-I(v,0.35-hh))/(2*hh);Iv=(I(v+hh,0.35)-I(v-hh,0.35))/(2*hh);Td=(Tch(0.6,d+hh)-Tch(0.6,d-hh))/(2*hh)
print("h' formula",Ix*Td/(Iv+Td),'numeric',(hrd(0.35+1e-5)-hrd(0.35-1e-5))/2e-5)
# overshoot condition at lower band edge for gate steps
for Vg in (0.6,0.65,0.7):
    G=lambda x,Vg=Vg: f(0.7-d_of(0.7,Vg,x),x); print('Vg',Vg,'increment at lower edge / band width',(end(G,xm,5e-6)-xm)/(xp-xm))
# IMPLY Thevenin values
VP,VQ,RG=1.2,1.6,17.5e3
def node(xp_,xq): return brentq(lambda w: I(VP-w,xp_)+I(VQ-w,xq)-w/RG,0,VQ,xtol=1e-15)
for xp0 in (0.1,0.8):
    w=node(xp0,0.1); vP=VP-w; vQ=VQ-w; G=I(vP,xp0)/vP if vP!=0 else np.nan; G0=I(0.1,xp0)/0.1
    for nm,q in (('chord at start',G),('read 0.1 V',G0)):
        print('xP',xp0,nm,'w',w,'vP',vP,'vQ',vQ,'GP uS',q*1e6,'Ueff',VQ-q*RG/(1+q*RG)*VP,'Reff k',RG/(1+q*RG)/1e3)
w=node(0.3,0.2);hh=1e-5
def dv(xp_): return VQ-node(xp_,0.2)
IxP=(I(VP-w,0.3+hh)-I(VP-w,0.3-hh))/(2*hh);IvP=(I(VP-w+hh,0.3)-I(VP-w-hh,0.3))/(2*hh);IvQ=(I(VQ-w+hh,0.2)-I(VQ-w-hh,0.2))/(2*hh)
print('dvQ/dxP formula',-IxP/(IvP+IvQ+1/RG),'numeric',(dv(0.3+hh)-dv(0.3-hh))/(2*hh))
# local switching time at the start for input 00, RG 16.5 and 17.5, nominal and perturbed
for RG_ in (16.5e3,17.5e3):
    RG=RG_; best=[]
    for p0,q0 in ((0.1,0.1),(0.09,0.09),(0.09,0.11),(0.09,0.1)):
        def rh(s,y):
            t=np.exp(s); w=node(y[0],y[1]); return [t*f(VP-w,y[0]),t*f(VQ-w,y[1])]
        sol=solve_ivp(rh,(np.log(1e-12),np.log(1.06e-4)),[p0,q0],method='LSODA',rtol=1e-9,atol=1e-12,max_step=0.05)
        m=max(max(abs(f(VP-node(*y),y[0])),abs(f(VQ-node(*y),y[1]))) for y in sol.y.T); best.append((p0,q0,0.1/m*1e9,sol.y[1,-1]))
    print('RG',RG,'local time ns, xQ at 106us',best)
