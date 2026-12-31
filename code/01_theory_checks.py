"""Numerical checks of Proposition 1, the interaction index, Proposition 2(e) and the two examples (EC.1.7-EC.1.8).

Usage:  python code/01_theory_checks.py --out out
Writes <out>/theory/theory_checks.txt and prints every check. Pure numpy; fixed seeds.
"""
import argparse, itertools, math, os
import numpy as np
_ap = argparse.ArgumentParser(); _ap.add_argument("--out", default="out"); _args = _ap.parse_args()
OUTDIR = os.path.join(os.path.abspath(_args.out), "theory"); os.makedirs(OUTDIR, exist_ok=True)
THEORY_FILE = os.path.join(OUTDIR, "theory_checks.txt")


import itertools, math, numpy as np
rng=np.random.default_rng(20261226)
P=("C","W","U","S")
def y_of(T, w,c,s, w2,c2,s2, omega, xN):
    # retained relative weights
    if "W" in T: a = w2/(1-omega) if omega<1 else w   # convention omega=1: W null
    else: a = w
    b = c2 if "U" in T else c
    d = s2 if "S" in T else s
    f = (1-omega) if "C" in T else 1.0
    return f*np.sum(a*b*d) + (omega*xN if "C" in T else 0.0)
def shapley_brute(w,c,s,w2,c2,s2,omega,xN):
    x=y_of((),w,c,s,w2,c2,s2,omega,xN); phi=dict.fromkeys(P,0.0)
    for order in itertools.permutations(P):
        T=[]; prev=x
        for p in order:
            T.append(p); cur=y_of(tuple(T),w,c,s,w2,c2,s2,omega,xN); phi[p]+=cur-prev; prev=cur
    return {p:v/24 for p,v in phi.items()}, x, y_of(P,w,c,s,w2,c2,s2,omega,xN)
WT={0:1/4,1:1/12,2:1/12,3:1/4}
def shapley_closed(w,c,s,w2,c2,s2,omega,xN):
    a0=w; a1=(w2/(1-omega) if omega<1 else w)
    z0=[np.ones_like(w), a0, c, s]; z1=[np.full_like(w,1-omega), a1, c2, s2]
    out={}
    for i,p in enumerate(P):
        others=[j for j in range(4) if j!=i]; tot=0
        for r in range(4):
            for S_ in itertools.combinations(others,r):
                prod=np.ones_like(w)
                for j in others: prod=prod*(z1[j] if j in S_ else z0[j])
                tot=tot+WT[r]*prod
        out[p]=float(np.sum((z1[i]-z0[i])*tot))
    out["C"]+=omega*xN
    return out
def rand_event(K=4,nN=1,omega=None):
    w=rng.dirichlet(np.ones(K)); c=rng.uniform(0,1,K); s=rng.uniform(-1,1,K)
    om=rng.uniform(0,0.6) if omega is None else omega
    w2=(1-om)*rng.dirichlet(np.ones(K)); c2=rng.uniform(0,1,K); s2=rng.uniform(-1,1,K)
    wN=om*rng.dirichlet(np.ones(nN)); cN=rng.uniform(0,1,nN); sN=rng.uniform(-1,1,nN)
    xN=(np.sum(wN*cN*sN)/om) if om>0 else 0.0
    return w,c,s,w2,c2,s2,om,xN
mx=0
for t in range(2000):
    ev=rand_event(K=rng.integers(1,6),nN=rng.integers(1,3))
    pb,x,x2=shapley_brute(*ev); pc=shapley_closed(*ev)
    mx=max(mx,max(abs(pb[p]-pc[p]) for p in P), abs(sum(pb.values())-(x2-x)))
print("closed form vs 24 orders, and efficiency: max abs err", mx)
# null-player checks
def check_null(which):
    w,c,s,w2,c2,s2,om,xN=rand_event()
    if which=="W": w2=(1-om)*w
    if which=="U": c2=c.copy()
    if which=="S": s2=s.copy()
    if which=="C": om=0.0; w2=w2/np.sum(w2); xN=0.0
    return shapley_closed(w,c,s,w2,c2,s2,om,xN)[which]
print("null player:", {z:max(abs(check_null(z)) for _ in range(200)) for z in P})
# Corollary 1: only C active
w,c,s,_,_,_,om,xN=rand_event(); ph=shapley_closed(w,c,s,(1-om)*w,c,s,om,xN); x=np.sum(w*c*s)
print("Cor1:", ph["C"], om*(xN-x), {p:round(ph[p],12) for p in P})
# omega=1 convention
w,c,s,w2,c2,s2,_,_=rand_event(); xN=0.3
ph1=shapley_closed(w,c,s,np.zeros_like(w),c2,s2,1.0,xN); print("omega=1: W=",ph1["W"]," sum=",sum(ph1.values())," x'-x=",xN-np.sum(w*c*s))



# Interaction index I(C,S): brute force vs closed form
def v(T,ev): w,c,s,w2,c2,s2,om,xN=ev; return y_of(tuple(T),*ev)-y_of((),*ev)
def interaction(i,j,ev):
    others=[p for p in P if p not in (i,j)]; tot=0
    for r in range(3):
        for T in itertools.combinations(others,r):
            wt=math.factorial(r)*math.factorial(4-r-2)/math.factorial(3)
            T=list(T); tot+=wt*(v(T+[i,j],ev)-v(T+[i],ev)-v(T+[j],ev)+v(T,ev))
    return tot
mx=0
for t in range(500):
    ev=rand_event(K=3); w,c,s,w2,c2,s2,om,xN=ev; a1=w2/(1-om)
    closed=-om*np.sum((s2-s)*(w*c/3+a1*c/6+w*c2/6+a1*c2/3))
    mx=max(mx,abs(closed-interaction("C","S",ev)))
print("I(C,S) closed form err:",mx)

# Prop 2 checks
def x_of(w,c,s): return float(np.sum(w*c*s))
# (a) symmetric adoption with shared complementary products -> rule (4) exactly, same lambda
errs={"S":0,"W":0,"U":0}
for t in range(1000):
    K=4; lam=rng.uniform(); 
    # S: shared pi=w*c
    w=rng.dirichlet(np.ones(K)); c=rng.uniform(0,1,K); si=rng.uniform(-1,1,K); sj=rng.uniform(-1,1,K)
    xi=x_of(w,c,si); xj=x_of(w,c,sj); xp=x_of(w,c,si+lam*(sj-si)); errs["S"]=max(errs["S"],abs(xp-(xi+lam*(xj-xi))))
    # W: shared c*s
    wi=rng.dirichlet(np.ones(K)); wj=rng.dirichlet(np.ones(K)); cs=rng.uniform(-1,1,K)
    xi=np.sum(wi*cs); xj=np.sum(wj*cs); xp=np.sum((wi+lam*(wj-wi))*cs); errs["W"]=max(errs["W"],abs(xp-(xi+lam*(xj-xi))))
    # U: shared w*s
    ws=w*rng.uniform(-1,1,K); ci=rng.uniform(0,1,K); cj=rng.uniform(0,1,K)
    xi=np.sum(ws*ci); xj=np.sum(ws*cj); xp=np.sum(ws*(ci+lam*(cj-ci))); errs["U"]=max(errs["U"],abs(xp-(xi+lam*(xj-xi))))
print("(a) symmetric adoption errors:",errs)
# old numerical example (heterogeneous pi, equal x)
wi=np.array([.5,.5]); si=np.array([.6,.2]); wj=np.array([.2,.8]); sj=np.array([-.4,.6]); one=np.ones(2)
print("example: x_i",x_of(wi,one,si),"x_j",x_of(wj,one,sj),"x_i' (lam=.5)",x_of(wi,one,si+.5*(sj-si)),"weight event x'",x_of(np.array([.8,.2]),one,si))
# (e) approximation bound with K_i != K_j via zero padding; partial adoption on A = K_i cap K_j
viol=0; worst=0
for t in range(20000):
    K=5; lam=rng.uniform()
    Ki=rng.uniform(size=K)<.8; Kj=rng.uniform(size=K)<.8
    if not Ki.any() or not Kj.any(): continue
    wi=np.where(Ki,rng.uniform(size=K),0); wi/=wi.sum(); wj=np.where(Kj,rng.uniform(size=K),0); wj/=wj.sum()
    ci=rng.uniform(size=K); cj=rng.uniform(size=K); si=rng.uniform(-1,1,K); sj=rng.uniform(-1,1,K)
    pii=wi*ci; pij=wj*cj; A=Ki&Kj
    xi=np.sum(pii*si); xj=np.sum(pij*sj)
    s2=np.where(A, si+lam*(sj-si), si); xp=np.sum(pii*s2)
    dev=abs(xp-(xi+lam*(xj-xi))); bound=lam*np.sum(np.abs(pii-pij))
    # general bound must account for criteria outside A: dev = lam*|sum_A pii (sj) - sum_A pii si ... | 
    worst=max(worst,dev-bound); viol+= dev>bound+1e-12
print("(e) bound violations:",viol,"max(dev-bound):",worst)



lines=[]
def say(*a):
    s=" ".join(str(x) for x in a); print(s); lines.append(s)
# Example 1: target choice
say("== Example 1: target choice ==")
w1=np.array([.5,.5]); s1=np.array([.6,-.2]); w2_=np.array([.8,.2]); s2_=np.array([.5,-1.0]); one=np.ones(2)
x1=x_of(w1,one,s1); x2=x_of(w2_,one,s2_); xj=0.6; om=0.25
for nm,x,sN in (("r1",x1,0.8),("r2",x2,-0.4)):
    xp=(1-om)*x+om*sN
    say(nm,"x=",round(x,4),"x_N=",sN,"omega=",om,"x'=",round(xp,4),"change=",round(xp-x,4),"distance to persuader before/after",round(abs(xj-x),4),round(abs(xj-xp),4))
# Example 2: granularity
say("== Example 2: granularity ==")
# Representation A (broad cost): before w=(.5,.5), s=(.8,-.6); after w=(.25,.75), s=(.8,.4); c=1
wA=np.array([.5,.5]); sA=np.array([.8,-.6]); wA2=np.array([.25,.75]); sA2=np.array([.8,.4])
phA=shapley_closed(wA,one,sA,wA2,one,sA2,0.0,0.0)
say("A: x",x_of(wA,one,sA),"x'",x_of(wA2,one,sA2),{p:round(v,4) for p,v in phA.items()})
# Representation B (split cost): before K={env,price} w=(.5,.5) s=(.8,-.6); add running cost with omega=.5, s=.9
wB=np.array([.5,.5]); sB=np.array([.8,-.6]); omB=0.5; xNB=0.9
phB=shapley_closed(wB,one,sB,(1-omB)*wB,one,sB,omB,xNB)
say("B: x",x_of(wB,one,sB),"x'",(1-omB)*x_of(wB,one,sB)+omB*xNB,{p:round(v,4) for p,v in phB.items()})
say("B after weights (env, price, running):",(1-omB)*wB[0],(1-omB)*wB[1],omB, " A-equivalent cost weight", (1-omB)*wB[1]+omB, "cost assessment", ((1-omB)*wB[1]*-0.6+omB*0.9)/((1-omB)*wB[1]+omB))
# Old criterion-first rule vs symmetric Shapley on random events
def old_rule(w,c,s,w2,c2,s2,om,xN):
    x=np.sum(w*c*s); dC=om*(xN-x); wt=(1-om)*w
    def sh3(a,b,d,a2,b2,d2): return (a2-a)*((b*d+b2*d2)/3+(b2*d+b*d2)/6)
    return {"C":dC,"W":float(np.sum(sh3(wt,c,s,w2,c2,s2))),"U":float(np.sum(sh3(c,wt,s,c2,w2,s2))),"S":float(np.sum(sh3(s,wt,c,s2,w2,c2)))}
diffs={p:[] for p in P}; mxeff=0
for t in range(5000):
    ev=rand_event(K=3); new=shapley_closed(*ev); old=old_rule(*ev)
    w,c,s,w2,c2,s2,om,xN=ev; mxeff=max(mxeff,abs(sum(old.values())-(sum(new.values()))))
    for p in P: diffs[p].append(abs(new[p]-old[p]))
say("old vs new rule: efficiency gap",mxeff,"median |diff| by channel",{p:round(float(np.median(d)),4) for p,d in diffs.items()},"share of events differing >0.01 in C:",round(float(np.mean(np.array(diffs['C'])>0.01)),3))
os.makedirs(OUTDIR,exist_ok=True)
open(THEORY_FILE,"w").write("\n".join(lines)+"\n")



lines=open(THEORY_FILE).read().strip().split("\n")
def say(*a):
    s=" ".join(str(x) for x in a); print(s); lines.append(s)
say("== Proposition 2(b): proportional effective weights, x_j = x_i != 0 ==")
pi_i=np.array([0.3,0.3]); pi_j=np.array([0.5,0.5]); s_i=np.array([0.5,0.5]); xi=pi_i@s_i
s_j=np.array([0.3,0.3]); xj=pi_j@s_j; lam=0.5; xp=pi_i@(s_i+lam*(s_j-s_i))
say("x_i",round(xi,4),"x_j",round(xj,4),"x_i' (lam=.5)",round(xp,4),"-> outcome leaves the degenerate interval:",abs(xp-xi)>1e-12)
say("== Proposition 2(b): non-proportional weights, same (x_i,x_j), different outcomes ==")
pi_i=np.array([0.5,0.5]); pi_j=np.array([0.2,0.8]); s_i=np.array([0.6,0.2]); xi=pi_i@s_i
for s_j in (np.array([-0.4,0.6]),np.array([0.4,0.4])):
    say(" s_j",s_j,"x_j",round(pi_j@s_j,4),"x_i'",round(pi_i@(s_i+0.5*(s_j-s_i)),4))
say("== Proposition 2(c): non-uniform adoption with shared pi ==")
pi=np.array([0.5,0.5]); s_i=np.array([0.2,0.2]); lam=np.array([0.8,0.2])
for s_j in (np.array([0.8,0.4]),np.array([0.4,0.8])):
    say(" s_j",s_j,"x_i",round(pi@s_i,4),"x_j",round(pi@s_j,4),"x_i'",round(pi@(s_i+lam*(s_j-s_i)),4))
open(THEORY_FILE,"w").write("\n".join(lines)+"\n")

