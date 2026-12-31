#!/usr/bin/env python3
"""The computer-assisted lemma of Section 10 (one interval). Needs numpy and python-flint. 5 to 10 minutes.
Claim: Phi(tau, tau') < K0 (2/pi) Lam(tau) Lam(tau') for all real tau, tau' different from 0, with K0 = 13/20. Here
  Phi = int 2 S b m P(t) P(t-tau) P(t-tau') dt dbeta,  Lam = int 2 S^2 P(t) P(t-tau) dt dbeta,  P(x) = S^2/(4 (cosh x - C)^2),
  S = sin beta, C = cos beta, b = S - beta C, nu = (beta - S C)/b, m = nu^2/4 - 6 C^2 - (9/2) C nu + 2 (S^2/(cosh t - C)) ((5/4) nu + 2 C),  0 < beta < pi.
Parts: A one of the two numbers is at most d1 in absolute value; B all other pairs except C; C both <= -T0 or both >= T0.
Elementary functions at the grid points are enclosed by arb (python-flint) and rounded outwards. The rest are sums, products and quotients of
doubles: every supremum is multiplied by 1+1e-11, every infimum by 1-1e-11, m is moved by 1e-10, every finished sum of terms >= 0 gets the
factor 1+1e-7 or 1-1e-7. The true relative rounding errors are below 1e-14, 1e-13 and 2e-9.
Before the proof two tests in ordinary floating point; after it two false statements that must not be accepted."""
import numpy as np, sys, time
from flint import arb, ctx
ctx.prec=100; np.seterr(all='ignore'); failed=[]
def check(name,ok,text=''):
    print(('ok    ' if ok else 'FAIL  ')+name+('  '+text if text else ''),flush=True)
    if not ok: failed.append(name)

def certify(a,dm=0.):       # a = (numerator, denominator of K0, 1/dt, cells in beta, ds/dt, T, T0, TP, d1/ds); dm is added to m, only for a control
 KAP=a[0]/a[1]; nq,NB,sq,T,T0,TP,n1=a[2:9]
 dt=1.0/nq; ds=sq/nq; db=float(np.pi)/NB; UP,DN=1+1e-11,1-1e-11; SU,SD=1+1e-7,1-1e-7; pi=float(np.pi); ar=dt*db; t0=time.time()
 def lohi(L):
     m=np.array([float(q.mid()) for q in L]); r=np.array([float(q.rad()) for q in L]); e=r*1.01+abs(m)*3e-16+1e-300; return m-e,m+e
 Bt=[arb.pi()*j/NB for j in range(NB+1)]; assert NB%2==0
 sA=[x.sin() for x in Bt]; cA=[x.cos() for x in Bt]; hA=[(x/2).sin() for x in Bt]; sA[0]=sA[-1]=hA[0]=arb(0); cA[0]=arb(1); cA[-1]=arb(-1)
 bA=[s-x*c for s,x,c in zip(sA,Bt,cA)]; nA=[arb(2)]+[(x-s*c)/b_ for x,s,c,b_ in zip(Bt[1:],sA[1:],cA[1:],bA[1:])]
 (S0,S1),(C0,C1),(H0,H1),(b0,b1),(n0,n1_)=[lohi(q) for q in (sA,cA,hA,bA,nA)]; S0,H0,b0=[np.maximum(q,0) for q in (S0,H0,b0)]
 z=[(arb(k)/nq/2).sinh() for k in range((2*T+12)*nq+1)]; z[0]=arb(0); Z0,Z1=[np.maximum(q,0) for q in lohi(z)]
 Sl=np.minimum(S0[:-1],S0[1:]); Sh=np.maximum(S1[:-1],S1[1:]); Cl,Ch=C0[1:],C1[:-1]; bl,bh=b0[:-1],b1[1:]; nl,nh=n0[1:],n1_[:-1]      # b increasing, nu and C decreasing in beta
 def mul(a,b,c,e): q=(a*c,a*e,b*c,b*e); return np.minimum.reduce(q),np.maximum.reduce(q)
 c2l=np.where((Cl<0)&(Ch>0),0,np.minimum(Cl**2,Ch**2)); c2h=np.maximum(Cl**2,Ch**2); cnl,cnh=mul(Cl,Ch,nl,nh)
 mil=nl**2/4-6*c2h-4.5*cnh-1e-10+dm; mih=nh**2/4-6*c2l-4.5*cnl+1e-10+dm; el,eh=1.25*nl+2*Cl-1e-12,1.25*nh+2*Ch+1e-12
 Dlo=lambda k,j:2*Z0[k]**2+2*H0[j]**2; Dhi=lambda k,j:2*Z1[k]**2+2*H1[j]**2          # cosh x - C = 2 sinh^2(x/2) + 2 sin^2(beta/2)
 def Psup(k,j):   # sup of P over |x| >= k/nq, beta in cell j: end points, or the interior maximum 1/(4 sinh^2 x) at C = 1/cosh x
     p=np.maximum(S1[j]**2/(4*Dlo(k,j)**2),S1[j+1]**2/(4*Dlo(k,j+1)**2)); p=np.where(np.isfinite(p),p,np.inf); y=Z0[k]**2; ich=1/(1+2*y)
     p=np.where((ich>=Cl[j]-1e-9)&(ich<=Ch[j]+1e-9),np.maximum(p,1/(16*y*(1+y))),p)*UP; return np.minimum(p,UP/db**2) if j==0 else p           # row 0: P <= 1/beta^2 (at most two such factors meet, because |tau|, |tau'| >= d1)
 def Pinf(k,j): return np.minimum(S0[j]**2/(4*Dhi(k,j)**2),S0[j+1]**2/(4*Dhi(k,j+1)**2))*DN
 def Eint(k1,k2,j,PS):   # interpolation error (ds^2/8) sup |P''|, P'' = P (4 + 10 C/D - 6 S^2/D^2); never more than sup P
     Dl,Dh=Dlo(k1,j),Dhi(k2,j+1); up=4+10*(Ch[j]/Dl if Ch[j]>0 else Ch[j]/Dh)-6*Sl[j]**2/Dh**2; lo=4+10*(Cl[j]/Dl if Cl[j]<0 else Cl[j]/Dh)-6*Sh[j]**2/Dl**2
     e=PS*np.maximum(np.maximum(up,-lo),0)*ds**2/8*UP; return np.where(np.isfinite(e),np.minimum(e,PS),PS)
 def weights(mh,ml,Gs,Gi,j):
     ma=np.maximum(np.maximum(mh,-ml),0); w=(2/3)*db**4 if j==0 else 2*Sh[j]*bh[j]            # row 0: 2 S b <= (2/3) beta^4
     return w*np.maximum(mh,0)*Gs*UP, 2*Sl[j]*bl[j]*np.maximum(-mh,0)*Gi*DN, w*ma*Gs*UP
 def shifts(ks,tk):
     J=tk[None,:]-ks[:,None]*sq; J0=J.min(); jj=np.arange(J0,J.max()+1); y1=np.where((jj+1>0)&(jj-sq<0),0,np.minimum(abs(jj-sq),abs(jj+1))); y2=np.maximum(abs(jj-sq),abs(jj+1))
     return J-J0,np.minimum(abs(jj),abs(jj+1)),np.maximum(abs(jj),abs(jj+1)),y1,y2
 def tailsrc(r1,r2,cT,j):  # source c' in (0,cT]: S^2 r^2/|w+c'|^4, sup and inf
     d=np.maximum(np.maximum(r1-cT,0)**2,r1**2 if Ch[j]<=0 else (r1*Sl[j])**2); d=np.maximum(d,np.where(Ch[j]*r1>=cT,r1**2-2*r1*cT*Ch[j],0))*DN
     D=(r2**2+cT**2+2*r2*cT*max(-Cl[j],0))*UP; s=(Sh[j]*r2)**2/d**2*UP
     if j==0: s=np.minimum(np.where(np.isfinite(s),s,np.inf),1.001/(r1*db)**2)
     return s,(Sl[j]*r1)**2/D**2*DN
 mmax=np.maximum(mih+2*(1+Ch)*np.maximum(eh,0),0); J3=float((2*Sh**3*bh*mmax).sum()*db*SU); J7=float((2*Sh**7*bh*mmax).sum()*db*SU)     # for the t-tails: S^2/D <= 1+C
 def exps(tk): return np.exp(tk*dt)*DN,np.exp((tk+1)*dt)*UP
 # ---------- part A: sup over beta of A = (b/S) (m_max)_+ (1+C)/(4(1-C)), by arb on cells of width 1/4000; beta <= 1/10: b/S <= beta^2/(3(1-beta^2/6)), (1+C)/(4(1-C)) <= 1/beta^2
 def supA(x0,x1,n):       # cells with exact rational end points; b increasing, nu and C decreasing, S concave
     X=[arb(x0)+(arb(x1)-arb(x0))*k/n for k in range(n+1)]; Q=[(x.sin(),x.cos(),x) for x in X]; q=[lohi(v) for v in ([s for s,c,x in Q],[c for s,c,x in Q],[s-x*c for s,c,x in Q],[(x-s*c)/(s-x*c) for s,c,x in Q])]
     s0=np.minimum(q[0][0][:-1],q[0][0][1:]); cl,ch=q[1][0][1:],q[1][1][:-1]; bu=q[2][1][1:]; nl_,nh_=q[3][0][1:],q[3][1][:-1]; cn=mul(cl,ch,nl_,nh_)[0]; csq=np.where((cl<0)&(ch>0),0,np.minimum(cl**2,ch**2))
     m=nh_**2/4-6*csq-4.5*cn+2*(1+ch)*np.maximum(1.25*nh_+2*ch,0)+1e-10+dm; return float((bu/s0*np.maximum(m,0)*(1+ch)/(4*(1-ch))).max()*(1+1e-10))
 Am=supA(arb(1)/10,arb(3),11600)
 nu1=float(((arb(1)/10-(arb(1)/10).sin()*(arb(1)/10).cos())/((arb(1)/10).sin()-arb(1)/10*(arb(1)/10).cos())).lower()); c1=float((arb(1)/10).cos().lower()); msm=1-6*c1**2-4.5*c1*nu1+4*(2.5+2)+1e-9+dm; Asm=msm/3/(1-.01/6)*(1+1e-9)
 assert mmax[(np.arange(NB)+1)*db>3.0-1e-9].max()==0
 # ---------- part B
 Tt=T+5; tk=np.arange(-Tt*nq,Tt*nq); k1=np.minimum(abs(tk),abs(tk+1)); k2=np.maximum(abs(tk),abs(tk+1)); M1=T*nq//sq; assert M1*sq==T*nq
 ks=np.concatenate([np.arange(-M1,-n1+1),np.arange(n1,M1+1)]); M=len(ks); I,x1,x2,y1,y2=shifts(ks,tk); cells=np.array([i for i in range(M-1) if ks[i+1]==ks[i]+1]); Mc=len(cells); Ic=I[cells]; c=cells
 r1,r2=exps(tk); cT=float(arb(-T).exp())*UP; Fp=np.zeros((M+2,M+2)); Fm=np.zeros((M+2,M+2)); L=np.zeros(M+2); Ls=np.zeros(M); Er=np.zeros((Mc,Mc+2)); El=np.zeros(Mc)
 for j in range(NB):
     P0s,P0i=Psup(k1,j),Pinf(k2,j); ql=Sl[j]**2/Dhi(k2,j+1)*DN; qh=Sh[j]**2/Dlo(k1,j)*UP; qh=np.minimum(np.where(np.isfinite(qh),qh,9.),(1+Ch[j])*UP); e1,e2=mul(2*ql,2*qh,el[j],eh[j]); ml,mh=mil[j]+e1-1e-10,mih[j]+e2+1e-10
     Wp,Wm,Wa=weights(mh,ml,P0s,P0i,j); WL=2*Sl[j]**2*P0i*DN; WLs=2*(db if j==0 else Sh[j])**2*P0s*UP; PS=Psup(x1,j); PSc=Psup(y1,j); E=Eint(y1,y2,j,PSc)[Ic]; Ts,Ti=tailsrc(r1,r2,cT,j)
     if j==0: assert (Wp*(abs(tk+.5)>.05*nq)).max()==0
     A=np.vstack([PS[I],Ts,Ts[::-1]]); Bq=np.vstack([Pinf(x2,j)[I],Ti,Ti[::-1]]); u=Wp>0
     if u.any(): Fp+=(A[:,u]*Wp[u])@A[:,u].T
     Fm+=(Bq*Wm)@Bq.T; L+=Bq@WL; Ls+=PS[I]@WLs; Er+=(E*Wa)@np.vstack([PSc[Ic],Ts,Ts[::-1]]).T; El+=E@WLs
 F=Fp*ar*SU-Fm*ar*SD; L=L*ar*SD; Ls=Ls*ar*SU; Er*=ar*SU; El*=ar*SU; lab=ks*ds; tt_all=None
 nl_=np.minimum(L[c]*np.exp(2*abs(lab[c])),L[c+1]*np.exp(2*abs(lab[c+1])))*np.exp(-2*ds); q5=(1-np.exp(-5.))**-4*1.001
 tt=2*max(q5**3*J7/6*np.exp(8*T-6.*Tt)/(2/pi*nl_.min()**2), q5**2*J3/2*np.exp(4*T0+4*ds-2.*Tt)/(2/pi*nl_.min()*L[M]))     # t-tails in units of K
 kp=(KAP-tt)*2/pi*(1-1e-12)
 edges=[int(ks[i])*sq for i in cells]; right=[int(ks[i]+1)*sq for i in cells]; neg=[(x,y) for x,y in zip(edges,right) if y<=0]; pos=[(x,y) for x,y in zip(edges,right) if x>=0]      # in units of dt
 chain=lambda q,lo,hi: q[0][0]==lo and q[-1][1]==hi and all(u[1]==v[0] for u,v in zip(q,q[1:]))
 cover=chain(neg,-T*nq,-n1*sq) and chain(pos,n1*sq,T*nq) and len(neg)+len(pos)==Mc
 print('cover: tail (-inf,%g], %d cells [%g,%g], |tau| <= %g in part A, %d cells [%g,%g], tail [%g,inf); neighbours share end points: %s'%(-T,len(neg),-T,-n1*ds,n1*ds,len(pos),n1*ds,T,T,cover))
 left=int(((ks[c+1]*sq<=-T0*nq).sum())**2+((ks[c]*sq>=T0*nq).sum())**2); cover=cover and (ks[c+1]*sq==-T0*nq).any() and (ks[c]*sq==T0*nq).any()
 fk=F-kp*np.outer(L,L); mx=np.maximum.reduce([fk[np.ix_(c,c)],fk[np.ix_(c+1,c)],fk[np.ix_(c,c+1)],fk[np.ix_(c+1,c+1)]]); Lm=np.maximum(Ls[c],Ls[c+1]); Lmin=np.minimum(L[c],L[c+1])-El; assert Lmin.min()>0
 G=mx+Er[:,:Mc]+Er[:,:Mc].T+kp*(np.outer(Lm,El)+np.outer(El,Lm)); R=G/(2/pi*np.outer(Lm,Lm))
 deep=ks[c+1]*sq<=-T0*nq; dp=ks[c]*sq>=T0*nq; ok=~(np.outer(deep,deep)|np.outer(dp,dp)); Rk=np.where(ok,R,-np.inf); i,k=np.unravel_index(np.argmax(Rk),R.shape); good=bool((G[ok]<0).all())
 print('mesh dt 1/%d, %d cells in beta, ds %.3f; K0 = %d/%d; t-tails at most %.1e of the right side'%(nq,NB,ds,a[0],a[1],tt)); cover=bool(cover and ok.sum()+left==Mc*Mc); print('B cells x cells: %d pairs, %d left to part C (both <= -%g or both >= %g); bound < 0 on all: %s; largest bound/((2/pi) Lam Lam) %.4f at %.2f, %.2f'%(ok.sum(),left,T0,T0,good,Rk.max(),lab[c[i]],lab[c[k]]))
 for z_,nm in ((M,'tail-'),(M+1,'tail+')):
     g=np.maximum(fk[c,z_],fk[c+1,z_])+Er[:,Mc+z_-M]+kp*El*L[z_]; u=~deep if z_==M else ~dp; good&=bool((g[u]<0).all()); r=(g/(2/pi*Lm*L[z_]))[u]; print('B cells x %s: g<0: %s; largest g/K %.4f at %.2f'%(nm,bool((g[u]<0).all()),r.max(),lab[c[u][np.argmax(r)]]))
 g=F[M,M+1]-kp*L[M]*L[M+1]; good&=bool(g<0); La=L[list(ks).index(n1)]; Amax=max(Am,Asm); ga=Amax*(1+1e-9)<KAP*2/pi*La; good&=bool(ga); print('B tail- x tail+: %.4f of K'%(F[M,M+1]/(2/pi*L[M]*L[M+1])))
 print('A: sup A <= %.5f (small beta %.4f), Lam(%.2f) >= %.4f, sup A/((2/pi) Lam) <= %.4f: %s'%(Am,Asm,n1*ds,La,Amax*pi/2/La,bool(ga))); print('parts A and B: %s  %.0fs'%(good,time.time()-t0),flush=True)
 # ---------- part C: c = eps in (0,e^-T0], c' = rho eps, rho in (0,1], x = t - ln c in [-(TP+5),X2]
 X2=T0-1; tk=np.arange(-(TP+5)*nq,X2*nq); k1=np.minimum(abs(tk),abs(tk+1)); k2=np.maximum(abs(tk),abs(tk+1)); r1,r2=exps(tk); u2=float(arb(-T0).exp())*UP*r2; assert u2.max()<1; ff=lambda u,C:1-2*u*C+u*u
 M1=TP*nq//sq; ks=np.arange(-M1,1); M=len(ks); I,x1,x2,y1,y2=shifts(ks,tk); cT=float(arb(-TP).exp())*UP; Fp=np.zeros(M+1); Fm=np.zeros(M+1); Er=np.zeros(M-1)
 for j in range(NB):
     gmn=(ff(np.minimum(Ch[j],u2),Ch[j]) if Ch[j]>0 else np.ones_like(u2))*DN; gmx=np.maximum(1,ff(u2,Cl[j]))*UP; qh=np.minimum(2*Sh[j]**2*u2/gmn,1+Ch[j])*UP; mh=mih[j]+max(eh[j],0)*2*qh+1e-10; ml=mil[j]+min(el[j],0)*2*qh-1e-10
     Wp,Wm,Wa=weights(mh,ml,Sh[j]**2*r2**2/gmn**2*UP,Sl[j]**2*r1**2/gmx**2*DN,j); P0s,P0i=Psup(k1,j),Pinf(k2,j); PS=Psup(x1,j); PSc=Psup(y1,j); Ts,Ti=tailsrc(r1,r2,cT,j)
     if j==0: assert Wp.max()==0
     Fp+=np.vstack([PS[I],Ts])@(Wp*P0s); Fm+=np.vstack([Pinf(x2,j)[I],Ti])@(Wm*P0i); Er+=Eint(y1,y2,j,PSc)[I[:-1]]@(Wa*P0s)
 F=Fp*ar*SU-Fm*ar*SD; Er*=ar*SU; up=np.maximum(F[:-2],F[1:-1])+Er; nr=np.exp(-2*ks*ds); tl=J3*(np.exp(-2.*X2)/2*(1-np.exp(-1.*X2))**-8+np.exp(-2.*(TP+5)))*1.001
 w=np.where(up<0,up*nr[1:],up*nr[:-1])*(1-1e-9); val=max(w.max(),F[M])+tl; print('C: x-tails at most %.2e; largest scaled bound on cells %.4f at sigma %.2f, tail cell %.4f'%(tl,w.max(),ks[np.argmax(w)]*ds,F[M]))
 print('part C: scaled Phi <= %.4f: %s  %.0fs'%(val,bool(val<0),time.time()-t0),flush=True)
 return bool(good),bool(val<0),cover

# ---------- tests in ordinary floating point: Gauss points in beta, trapezoid rule in t
def values(tau,ta2,coef=4.5):       # Phi from the density with the gradients of both sources, Phi from m, Lam(tau), Lam(tau')
    x,w=np.polynomial.legendre.leggauss(240); be=(x+1)*np.pi/2; w=w*np.pi/2; n=6000; t=(np.arange(n)+.5)/n*44-22; t=t[:,None]; S,C=np.sin(be),np.cos(be); b=S-be*C; nu=(be-S*C)/b
    D=lambda s: np.cosh(t-s)-C; P=lambda s: S*S/(4*D(s)**2); e=lambda s: (-S*np.sinh(t-s)/D(s),C-S*S/D(s))          # unit vectors, components along t and beta
    p=tuple(2*q for q in e(0.)); e1,e2=e(tau),e(ta2); d=lambda u,v: u[0]*v[0]+u[1]*v[1]; v=(0*t,nu+0*t); pv=(p[0]+v[0],p[1]+v[1]); W=2*S*b*P(0.)*P(tau)*P(ta2)
    m2=.5+nu**2/4-d(p,v)/2-d(e1,e2)+(d(e1,pv)+d(e2,pv))/2; m=nu**2/4-6*C*C-coef*C*nu+S*S/D(0.)*(2.5*nu+4*C); I=lambda F: float((F@w).sum()*44/n)
    return I(W*m2),I(W*m),I(2*S*S*P(0.)*P(tau)),I(2*S*S*P(0.)*P(ta2))
q=[values(*x) for x in ((1.,-1.5),(-2.,-.7),(.8,2.5))]; q9=[values(*x,coef=4.) for x in ((1.,-1.5),(-2.,-.7),(.8,2.5))]
check('the density with the gradients of the two sources and the function m give the same Phi; with 4 in the place of 9/2 they do not',all(abs(x[0]/x[1]-1)<1e-4 for x in q) and all(abs(x[0]/x[1]-1)>.01 for x in q9),' '.join('%.6f/%.6f'%x[:2] for x in q))
v=values(-5.861,-1.881); k=v[1]*np.pi/2/v[2]/v[3]; check('Phi/((2/pi) Lam Lam) near its maximum, at (-5.861,-1.881)',abs(k-.511)<.001,'%.4f'%k)
quick=len(sys.argv)>1 and sys.argv[1]=='quick'
main=(3,4,200,640,10,10,5,7,3) if quick else (13,20,300,1100,6,10,5,7,5)
r=certify(main); check('the lemma with the constant %d/%d, all three parts and the cover'%main[:2],all(r))
r=certify((1,2,200,640,10,10,5,7,3)); check('control: the false statement with the constant 1/2 is not accepted',not r[0])
r=certify((3,4,200,640,10,10,5,7,3),dm=.5); check('control: with m + 1/2 in the place of m parts B and C are not accepted',not r[0] and not r[1])
print('RESULT '+(('ALL CHECKS PASSED' if not quick else 'QUICK RUN PASSED, only the constant 3/4') if not failed else 'FAILED: '+'; '.join(failed))); sys.exit(1 if failed else 0)
