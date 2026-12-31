// The computer-assisted lemma of Section 10 a second time, written separately from interval.py: interval arithmetic on boxes (no monotonicity in beta of P),
// series for b and nu, other cells. Statement, letters and the parts A, B, C as in the head of interval.py. The split into parts, the bound for the second
// derivative of P and the bounds for large |t| are the same mathematics in both programs.
// Rounding: the rounding mode is never changed. Every operation is moved outwards by 3e-14 of its value, every finished sum by 1e-7, which is more than the
// errors of double precision in any order of summation, with or without fused operations. Needed: IEEE doubles (x86-64 with SSE2, or arm64) and no -ffast-math.
// Compile: g++ -O2 -ffp-contract=off interval2.cpp -o interval2 -lopenblas    (macOS: clang++ -O2 -ffp-contract=off interval2.cpp -o interval2 -framework Accelerate)
// Run: ./interval2  (constant 13/20, about 5 minutes)  or  ./interval2 K0 1/dt cells_in_beta ds/dt T 2*T0 TP d1/ds
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
using namespace std; typedef vector<double> V;
struct I{double l,h;};
static inline I o(double l,double h){return {l-fabs(l)*3e-14-1e-300,h+fabs(h)*3e-14+1e-300};}       // libm errors are below 1e-15 relative; margin 3e-14
static inline I operator+(I a,I b){return o(a.l+b.l,a.h+b.h);} static inline I operator-(I a,I b){return o(a.l-b.h,a.h-b.l);}
static inline I operator*(I a,I b){double p=a.l*b.l,q=a.l*b.h,r=a.h*b.l,s=a.h*b.h; return o(min(min(p,q),min(r,s)),max(max(p,q),max(r,s)));}
static inline I operator*(double k,I a){return I{k,k}*a;}
static inline I sqr(I a){double p=a.l*a.l,q=a.h*a.h; return (a.l<=0&&a.h>=0)?o(0,max(p,q)):o(min(p,q),max(p,q));}
static inline I inv(I a){return a.l>0?o(1/a.h,1/a.l):I{a.h>0?1/a.h*(1-1e-13):0,INFINITY};}        // only for quantities known to be >= 0
static double ser(double x){double s=0,t=x*x*x/6;for(int k=1;k<60;k++){s+=t;t*=-x*x/((2*k+2.)*(2*k+3.));}return s;}          // x - sin x = x^3/6 - ...
int main(int ac,char**av){ const char*df[]={"","0.65","300","1100","6","9","9","6","5"}; if(ac<9)av=(char**)df; double KAP=atof(av[1]); int nq=atoi(av[2]),NB=atoi(av[3]),sq=atoi(av[4]),T=atoi(av[5]); double T0=atoi(av[6])/2.; int TP=atoi(av[7]),n1=atoi(av[8]);
 const double pi=M_PI; double dt=1./nq,ds=sq*dt,db=pi/NB,SU=1+1e-7,SD=1-1e-7; vector<I> S(NB),C(NB),b(NB),nu(NB),m0(NB),el(NB); V mm(NB);
 for(int j=0;j<NB;j++){ double x=j*db,y=(j+1)*db; double sx=sin(x),sy=(j==NB-1)?0:sin(y); S[j]=o(max(0.,min(sx,sy)-1e-15),(x<=pi/2&&y>=pi/2)?1:max(sx,sy)+1e-15); C[j]=o(max(-1.,cos(y)-1e-15),min(1.,cos(x)+1e-15));
   // b = sin x - x cos x = (x - x cos x) - (x - sin x) = 2 x sin^2(x/2) - ser(x);  b nu = (2x - sin 2x)/2 = ser(2x)/2 ; for small x by their own series
   auto B=[&](double u){ if(u<1){double s=0,t=u*u*u/6;for(int k=1;k<25;k++){s+=2*k*t;t*=-u*u/((2*k+2.)*(2*k+3.));}return s;} return 2*u*sin(u/2)*sin(u/2)-ser(u);}; auto N=[&](double u){return u<=0?2.:0.5*ser(2*u)/B(u);};
   b[j]=I{max(0.,B(x)*(1-1e-12)),B(y)*(1+1e-12)}; nu[j]=I{N(y)*(1-1e-12),N(x)*(1+1e-12)};          // b increasing, nu decreasing 
   m0[j]=0.25*sqr(nu[j])-6*sqr(C[j])-4.5*(C[j]*nu[j]); el[j]=1.25*nu[j]+2*C[j]; mm[j]=max(0.,m0[j].h+2*(1+C[j].h)*max(0.,el[j].h)+1e-12); }
 double J3=0,J7=0; for(int j=0;j<NB;j++){J3+=2*pow(S[j].h,3)*b[j].h*mm[j]*db*SU;J7+=2*pow(S[j].h,7)*b[j].h*mm[j]*db*SU;}
 // P over |x| in [k1,k2]/nq and beta cell j : S^2/(4 (cosh x - C)^2)
 int Kmax=(2*T+12)*nq; V chm(Kmax+2); for(int k=0;k<=Kmax+1;k++){double q=sinh(k*dt/2);chm[k]=2*q*q;}               // cosh x - 1
 V omc_l(NB),omc_h(NB); for(int j=0;j<NB;j++){double p=sin(j*db/2),q=sin((j+1)*db/2);omc_l[j]=2*p*p;omc_h[j]=2*q*q;}   // 1 - C
 auto Dd=[&](int k1,int k2,int j){return o(chm[k1]+omc_l[j],chm[k2]+omc_h[j]);};
 auto P=[&](int k1,int k2,int j){I r=0.25*(sqr(S[j])*sqr(inv(Dd(k1,k2,j)))); if(j==0) r.h=min(r.h,1/(db*db)*(1+1e-12)); r.l=max(r.l,0.); return r;};     // row 0: P <= 1/beta^2
 auto Q=[&](int k1,int k2,int j){I d=inv(Dd(k1,k2,j)); if(!isfinite(d.h)) return P(k1,k2,j).h; I u=I{4,4}+10*(C[j]*d)-6*(sqr(S[j])*sqr(d)); double p=P(k1,k2,j).h,e=p*max(fabs(u.l),fabs(u.h))*ds*ds/8*(1+1e-12); return min(e,p);};  // (ds^2/8) sup|P''|
 // source c' in (0,cT]: S^2/(r^2 ((rho - C)^2 + S^2)^2), rho = c'/r
 auto TS=[&](double r1,double r2,double cT,int j){I R=o(r1,r2),rho=o(0,cT/r1); rho.l=0; I d=sqr(rho-C[j])+sqr(S[j]); I q=sqr(S[j])*inv(sqr(R))*sqr(inv(d)); double cap=1.001/(r1*r1*db*db); if(j==0) q.h=min(q.h,cap); q.l=max(q.l,0.); return q;};
 // weights from m-box and G-box
 auto Wt=[&](I m,I G,int j,double&wp,double&wm,double&wa){ I w=2*(S[j]*b[j]); if(j==0) w=I{0,(2./3)*pow(db,4)*(1+1e-12)}; double ma=max(fabs(m.l),fabs(m.h)); wp=m.h>0?w.h*m.h*G.h*(1+1e-12):0; wm=m.h<0?w.l*(-m.h)*G.l*(1-1e-12):0; wa=w.h*ma*G.h*(1+1e-12);};
 auto k12=[&](int jj,int&a,int&c){a=min(abs(jj),abs(jj+1));c=max(abs(jj),abs(jj+1));}; auto c12=[&](int jj,int&a,int&c){int p=jj-sq,q=jj+1;a=(p<0&&q>0)?0:min(abs(p),abs(q));c=max(abs(p),abs(q));};
 bool good=true;
 { // ---- parts A, B
 int Tt=T+5,nt=2*Tt*nq; vector<int> ks; int M1=T*nq/sq; if(M1*sq!=T*nq){puts("mesh");return 1;} for(int k=-M1;k<=-n1;k++)ks.push_back(k); for(int k=n1;k<=M1;k++)ks.push_back(k); int M=ks.size(); vector<int> ce; for(int i=0;i+1<M;i++) if(ks[i+1]==ks[i]+1)ce.push_back(i); int Mc=ce.size();
 int J0=-(Tt+T)*nq-1,nJ=2*(Tt+T)*nq+3; V F1((M+2)*(M+2)),F2((M+2)*(M+2)),L(M+2),Ls(M),Er(Mc*(Mc+2)),El(Mc); V A((M+2)*nt),B((M+2)*nt),AW((M+2)*nt),E(Mc*nt),Sc((Mc+2)*nt),wp(nt),wm(nt),wa(nt),wl(nt),ws(nt),ph(nJ),pl(nJ),pc(nJ),pe(nJ); double cT=exp(-(double)T)*(1+1e-13);
 for(int j=0;j<NB;j++){ for(int q=0;q<nJ;q++){int a,c;k12(q+J0,a,c);I p=P(a,c,j);ph[q]=p.h;pl[q]=p.l;c12(q+J0,a,c);pc[q]=P(a,c,j).h;pe[q]=Q(a,c,j);}
  for(int i=0;i<nt;i++){int tk=i-Tt*nq,a,c;k12(tk,a,c); I p0=P(a,c,j),d=inv(Dd(a,c,j)); I q=sqr(S[j])*d; q.l=max(q.l,0.); q.h=isfinite(q.h)?min(q.h,(1+C[j].h)*(1+1e-13)):(1+C[j].h)*(1+1e-13); I m=m0[j]+2*(q*el[j]); Wt(m,p0,j,wp[i],wm[i],wa[i]); wl[i]=2*S[j].l*S[j].l*p0.l*(1-1e-12); double sh=j?S[j].h:db; ws[i]=2*sh*sh*p0.h*(1+1e-12); if(j==0&&wp[i]>0&&a>nq/20){puts("row0");return 1;}
   I ts=TS(exp(tk*dt)*(1-1e-13),exp((tk+1)*dt)*(1+1e-13),cT,j); int im=nt-1-i; A[M*nt+i]=ts.h;A[(M+1)*nt+im]=ts.h;B[M*nt+i]=ts.l;B[(M+1)*nt+im]=ts.l;Sc[Mc*nt+i]=ts.h;Sc[(Mc+1)*nt+im]=ts.h;}
  for(int s=0;s<M;s++)for(int i=0;i<nt;i++){int q=i-Tt*nq-ks[s]*sq-J0;A[s*nt+i]=ph[q];B[s*nt+i]=pl[q];} for(int s=0;s<Mc;s++)for(int i=0;i<nt;i++){int q=i-Tt*nq-ks[ce[s]]*sq-J0;Sc[s*nt+i]=pc[q];E[s*nt+i]=pe[q]*wa[i];}
  int i0=nt,i1=0; for(int i=0;i<nt;i++)if(wp[i]>0){i0=min(i0,i);i1=i+1;}
  if(i1>i0){ for(int s=0;s<M+2;s++)for(int i=i0;i<i1;i++)AW[s*nt+i]=wp[i]>0?A[s*nt+i]*wp[i]:0; cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M+2,M+2,i1-i0,1,&AW[i0],nt,&A[i0],nt,1,&F1[0],M+2);}
  for(int s=0;s<M+2;s++)for(int i=0;i<nt;i++){AW[s*nt+i]=B[s*nt+i]*wm[i];L[s]+=B[s*nt+i]*wl[i];} cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M+2,M+2,nt,1,&AW[0],nt,&B[0],nt,1,&F2[0],M+2);
  for(int s=0;s<M;s++)for(int i=0;i<nt;i++)Ls[s]+=A[s*nt+i]*ws[i]; for(int s=0;s<Mc;s++)for(int i=0;i<nt;i++)El[s]+=pe[i-Tt*nq-ks[ce[s]]*sq-J0]*ws[i];
  cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,Mc,Mc+2,nt,1,&E[0],nt,&Sc[0],nt,1,&Er[0],Mc+2); }
 double ar=dt*db; int W=M+2; V F(W*W); for(int i=0;i<W*W;i++)F[i]=ar*(F1[i]*SU-F2[i]*SD); for(auto&x:L)x*=ar*SD; for(auto&x:Ls)x*=ar*SU; for(auto&x:Er)x*=ar*SU; for(auto&x:El)x*=ar*SU;
 double nl=1e9; for(int s=0;s<M;s++) nl=min(nl,L[s]*exp(2*fabs(ks[s]*ds))); nl*=exp(-2*ds); double q5=pow(1-exp(-5.),-4)*1.001, tt=2*max(q5*q5*q5*J7/6*exp(8.*T-6.*Tt)/(2/pi*nl*nl),q5*q5*J3/2*exp(4*T0+4*ds-2.*Tt)/(2/pi*nl*L[M])); double kp=(KAP-tt)*2/pi*(1-1e-12); long nc=0,bad=0; double worst=-1e9; int wi=0,wk=0;
 for(int i=0;i<Mc;i++)for(int k=0;k<Mc;k++){int a=ce[i],c=ce[k]; bool d1=ks[a+1]*ds<=-T0+1e-9&&ks[c+1]*ds<=-T0+1e-9,d2=ks[a]*ds>=T0-1e-9&&ks[c]*ds>=T0-1e-9; if(d1||d2)continue; double g=-1e300; for(int u=0;u<2;u++)for(int v=0;v<2;v++)g=max(g,F[(a+u)*W+c+v]-kp*L[a+u]*L[c+v]);
   double la=max(Ls[a],Ls[a+1]),lc=max(Ls[c],Ls[c+1]); g+=Er[i*(Mc+2)+k]+Er[k*(Mc+2)+i]+kp*(la*El[k]+El[i]*lc); nc++; if(!(g<0))bad++; g/=2/pi*la*lc; if(g>worst){worst=g;wi=a;wk=c;} }
 printf("mesh dt 1/%d NB %d ds %.4f T %d T0 %.1f d1 %.3f K0 %.4f; t-tails %.1e\nB cells x cells: %ld cells, %ld bad, largest G/K %.4f at %.2f %.2f\n",nq,NB,ds,T,T0,n1*ds,KAP,tt,nc,bad,worst,ks[wi]*ds,ks[wk]*ds); good&=bad==0;
 for(int z=0;z<2;z++){double w=-1e9;int wa_=0; for(int i=0;i<Mc;i++){int a=ce[i]; if(z==0?ks[a+1]*ds<=-T0+1e-9:ks[a]*ds>=T0-1e-9)continue; double g=max(F[a*W+M+z]-kp*L[a]*L[M+z],F[(a+1)*W+M+z]-kp*L[a+1]*L[M+z])+Er[i*(Mc+2)+Mc+z]+kp*El[i]*L[M+z]; if(!(g<0)||min(L[a],L[a+1])-El[i]<=0)good=false; g/=2/pi*max(Ls[a],Ls[a+1])*L[M+z]; if(g>w){w=g;wa_=a;}} printf("B cells x tail%c: largest g/K %.4f at %.2f\n",z?'+':'-',w,ks[wa_]*ds); good&=w<0;}
 double g=F[M*W+M+1]-kp*L[M]*L[M+1]; good&=g<0; printf("B tail- x tail+: %.4f of K\n",F[M*W+M+1]/(2/pi*L[M]*L[M+1]));
 // part A: A(beta) = (b/S)(m_max)_+ (1+C)/(4(1-C)) on 40000 cells from 0.05 to 3.0; below 0.05: (1/3)(beta/S) m_max, m_max <= 1 - 6 C^2 - 4.5 C nu + 18
 double Am=0; int NA=40000; for(int j=0;j<NA;j++){double x=0.05+2.95*j/NA,y=0.05+2.95*(j+1)/NA; auto Bf=[&](double u){double s=0,t=u*u*u/6;for(int k=1;k<30;k++){s+=2*k*t;t*=-u*u/((2*k+2.)*(2*k+3.));}return s;}; I c=o(cos(y),cos(x)),n=o(0.5*ser(2*y)/Bf(y)*(1-1e-11),0.5*ser(2*x)/Bf(x)*(1+1e-11)); double sl=min(sin(x),sin(y))*(1-1e-13); double m=(0.25*sqr(n)-6*sqr(c)-4.5*(c*n)).h+2*(1+c.h)*max(0.,1.25*n.h+2*c.h)+1e-11; Am=max(Am,Bf(y)*(1+1e-11)/sl*max(m,0.)*(1+c.h)/(4*(1-c.h)));}
 {double x=0.05,n=0.5*ser(2*x)/(sin(x)-x*cos(x))*(1-1e-9); Am=max(Am,(1-6*cos(x)*cos(x)-4.5*cos(x)*n+18+1e-9)/3*(x/sin(x))); for(int j=0;j<NB;j++)if((j+1)*db>3.0&&mm[j]>0)good=false;}
 int s1=0;while(ks[s1]!=n1)s1++; bool ga=Am*(1+1e-9)<KAP*2/pi*L[s1]; good&=ga; printf("A: sup A <= %.5f, Lam(%.3f) >= %.4f, ratio %.4f\nparts A and B: %s\n",Am,n1*ds,L[s1],Am*pi/2/L[s1],good?"True":"False"); fflush(stdout); }
 bool gc=true; { // ---- part C
 double X2=T0-1; int na=(TP+5)*nq,nt=na+(int)lround(X2*nq); int M1=TP*nq/sq,M=M1+1; if(M1*sq!=TP*nq){puts("mesh");return 1;} int J0=-na-1,nJ=nt+TP*nq+sq+3; V Fp(M+1),Fm(M+1),Er(M),ph(nJ),pl(nJ),pe(nJ); double cT=exp(-(double)TP)*(1+1e-13);
 for(int j=0;j<NB;j++){ for(int q=0;q<nJ;q++){int a,c;k12(q+J0,a,c);I p=P(a,c,j);ph[q]=p.h;pl[q]=p.l;c12(q+J0,a,c);pe[q]=Q(a,c,j);}
  for(int i=0;i<nt;i++){int tk=i-na,a,c;k12(tk,a,c); double r1=exp(tk*dt)*(1-1e-13),r2=exp((tk+1)*dt)*(1+1e-13); I u={0,exp(-T0)*(1+1e-13)*r2}; if(u.h>=1){puts("u");return 1;} I f=sqr(u-C[j])+sqr(S[j]); f.l=max(f.l,(1-u.h)*(1-u.h)*(1-1e-13)); I G=sqr(S[j])*sqr(I{r1,r2})*sqr(inv(f)); I q=2*(u*(sqr(S[j])*inv(f))); q.l=0;q.h=min(q.h,(1+C[j].h)*(1+1e-13)); I m=m0[j]+2*(q*el[j]);
   double wp,wm,wa; Wt(m,G,j,wp,wm,wa); I p0=P(a,c,j); if(j==0&&wp>0){puts("row0C");return 1;} wp*=p0.h*(1+1e-13);wm*=p0.l*(1-1e-13);wa*=p0.h*(1+1e-13); for(int s=0;s<M;s++){int q_=i-na-(s-M1)*sq-J0; Fp[s]+=wp*ph[q_];Fm[s]+=wm*pl[q_]; if(s<M-1)Er[s]+=wa*pe[q_];} I ts=TS(r1,r2,cT,j); Fp[M]+=wp*ts.h;Fm[M]+=wm*ts.l; } }
 double ar=dt*db,tl=J3*(exp(-2*X2)/2*pow(1-exp(-X2),-8)+exp(-2.*(TP+5)))*1.001,w=-1e9; int ws=0; for(int s=0;s+1<M;s++){double g=max(ar*(Fp[s]*SU-Fm[s]*SD),ar*(Fp[s+1]*SU-Fm[s+1]*SD))+ar*SU*Er[s]; double z=g<0?g*exp(-2*(s+1-M1)*ds):g*exp(-2*(s-M1)*ds); z+=1e-9; if(z>w){w=z;ws=s;}} double tc=ar*(Fp[M]*SU-Fm[M]*SD); gc=max(w,tc)+tl<0;
 printf("C: x-tails %.2e, cells %.4f at sigma %.2f, tail cell %.4f\npart C: scaled Phi <= %.4f %s\n",tl,w,(ws-M1)*ds,tc,max(w,tc)+tl,gc?"True":"False"); }
 printf("constant %.4f\nRESULT %s\n",KAP,(good&&gc)?"ALL CHECKS PASSED":"FAILED"); return (good&&gc)?0:1; }
