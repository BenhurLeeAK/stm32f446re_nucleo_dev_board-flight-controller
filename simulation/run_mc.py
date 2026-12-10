import sys, json, math
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import waypoint_sim as w

BASE={'tau_flight':2.0,'kf_qa':2.0,'vel_aid':True}
CASES={
 'A_nominal':BASE,
 'B_bench_tau_in_flight':dict(BASE,tau_flight=0.5,vel_aid=False),
 'C_no_velocity_aid':dict(BASE,vel_aid=False),
 'G0_ideal_gps':dict(BASE,gps_scale=0.0),
 'G1_gps_x0.5':dict(BASE,gps_scale=0.5),
 'G2_gps_x2':dict(BASE,gps_scale=2.0),
 'W0_no_wind':dict(BASE,wind=(0.0,0.0),gust_sigma=0.0),
}
SEEDS=list(range(1,11))
def job(a):
    name,seed=a
    r=w.simulate(seed,params=CASES[name]); mt,_=w.metrics(r)
    mt['z_cut']=r['z_cut']; mt['seed']=seed; mt['case']=name
    return mt
if __name__=='__main__':
    jobs=[(n,s) for n in CASES for s in SEEDS]
    with Pool(2) as p: out=p.map(job,jobs)
    json.dump(out,open('mc_results.json','w'))
    for n in CASES:
        o=[x for x in out if x['case']==n]
        ok=[x for x in o if x['n_wp']==4 and x['max_tilt']<45 and x['land_err']<20]
        def ms(k,L=ok):
            v=np.array([x[k] for x in L]); return (v.mean(),v.std()) if len(v) else (float('nan'),)*2
        miss=[m for x in ok for m in x['wp_miss']]
        print(n,'completed %d/%d'%(len(ok),len(o)),'xt %.1f±%.1f'%ms('xtrack_rms'),'alt %.2f±%.2f'%ms('alt_rms'),'roll %.1f pitch %.1f'%(ms('roll_err_rms')[0],ms('pitch_err_rms')[0]),'land %.1f±%.1f'%ms('land_err'),'miss mean %.1f max %.1f'%(np.mean(miss) if miss else float('nan'),max(miss) if miss else float('nan')),'T %.0f'%ms('mission_t')[0],'tilt %.0f'%ms('max_tilt')[0])
