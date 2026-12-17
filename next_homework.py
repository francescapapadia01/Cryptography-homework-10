"""
Next homework: GBM, Ornstein-Uhlenbeck, multinomial-Poisson limit,
Markov and Chebyshev inequalities.
Run: python next_homework.py
Requires: numpy, matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt

def simulate_gbm(s0, mu, sigma, T, n, rng):
    dt=T/n
    t=np.linspace(0,T,n+1)
    dW=rng.normal(0,np.sqrt(dt),n)
    path=np.r_[s0, s0*np.exp(np.cumsum((mu-.5*sigma**2)*dt+sigma*dW))]
    return t,path

def simulate_ou(x0, theta, level, eta, T, n, rng):
    dt=T/n; t=np.linspace(0,T,n+1)
    decay=np.exp(-theta*dt)
    sd=eta*np.sqrt((1-decay**2)/(2*theta))
    path=np.empty(n+1); path[0]=x0
    for i in range(n):
        path[i+1]=level+(path[i]-level)*decay+sd*rng.normal()
    return t,path

def multinomial_poisson_limit(lambdas, n_values, samples=100000, seed=20261217):
    rng=np.random.default_rng(seed); lambdas=np.asarray(lambdas,float)
    output={}
    for n in n_values:
        if n <= lambdas.sum(): raise ValueError("n must exceed sum(lambdas)")
        p=np.r_[lambdas/n,1-lambdas.sum()/n]
        output[n]=rng.multinomial(n,p,size=samples)[:,:-1]
    return output

def main():
    T,n=1.0,1000; rng=np.random.default_rng(20261217)
    t,g=simulate_gbm(100,.08,.25,T,n,rng)
    _,o=simulate_ou(80,3,100,12,T,n,rng)
    plt.figure(figsize=(8,4.8)); plt.plot(t,g,label="GBM"); plt.plot(t,o,label="OU")
    plt.axhline(100,ls="--",label="OU long-run mean")
    plt.xlabel("Time"); plt.ylabel("Value"); plt.legend(); plt.tight_layout()
    plt.savefig("gbm_ou_trajectories.png",dpi=180); plt.close()

    rng=np.random.default_rng(20261218); paths=500; dt=T/n
    decay=np.exp(-3*dt); sd=12*np.sqrt((1-decay**2)/6)
    gp=np.full(paths,100.); op=np.full(paths,80.)
    gmean=np.empty(n+1); omean=np.empty(n+1); gmean[0]=gp.mean(); omean[0]=op.mean()
    for i in range(n):
        gp*=np.exp((.08-.5*.25**2)*dt+.25*np.sqrt(dt)*rng.normal(size=paths))
        op=100+(op-100)*decay+sd*rng.normal(size=paths)
        gmean[i+1]=gp.mean(); omean[i+1]=op.mean()
    plt.figure(figsize=(8,4.8)); plt.plot(t,gmean,label="GBM empirical")
    plt.plot(t,100*np.exp(.08*t),"--",label="GBM theoretical")
    plt.plot(t,omean,label="OU empirical")
    plt.plot(t,100-20*np.exp(-3*t),"--",label="OU theoretical")
    plt.xlabel("Time"); plt.ylabel("Ensemble mean"); plt.legend(); plt.tight_layout()
    plt.savefig("gbm_ou_means.png",dpi=180); plt.close()

    print("GBM and OU figures saved.")
    vals=multinomial_poisson_limit([2.,3.],[20,100,1000,10000])
    for n,x in vals.items():
        print(f"n={n}: empirical rare-cell means {x.mean(axis=0)}; limits [2,3]")
    print("Poisson limit and inequality proofs are in the accompanying PDF.")

if __name__=="__main__": main()
