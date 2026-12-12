import sys, numpy as np; sys.argv=['x','60','2026']
sys.path.insert(0,'/home/claude/scripts'); sys.path.insert(0,'/home/claude/takeoff')
import generate_takeoff_data as g, sim
from scipy.optimize import minimize
areas={k:(v[0]) for m,sz in g.WINGS.items() for s,v in sz.items() for k in [f"{m} {s}"]}
R=g.rows
def pred(x):
    p=dict(sim.P); p['a_leg'],p['CL'],p['tau'],p['vmax'],p['kw']=x
    out=[]
    for r in R:
        S=areas[r['key']]; m=r['kilo']+r['gear']
        d,_=sim.run(0.0,10.0,r['w'],r['theta'],S=S,m=m,p=p)   # wind angle rel. to run heading
        out.append(d if d==d else 12)
    return np.array(out)
y=np.array([r['d'] for r in R])
f=lambda x: np.mean((pred(x)-y)**2) + (1e3 if min(x)<=0.2 or x[2]>2.0 or x[3]>7.5 or x[4]>1.0 else 0)
res=minimize(f,[2.4,1.0,1.2,6.0,0.7],method='Nelder-Mead',options=dict(xatol=1e-2,fatol=1e-3,maxiter=120))
print(res.x, 'rmse', res.fun**.5, 'base rmse', y.std())
yp=pred(res.x); print('corr',np.corrcoef(yp,y)[0,1])
for c in ['Hafif','Orta','Güçlü']:
    i=[k for k,r in enumerate(R) if r['cat']==c]; print(c,y[i].mean().round(1),yp[i].mean().round(1))
