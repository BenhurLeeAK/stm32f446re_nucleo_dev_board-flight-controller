"""Waypoint mission with the GPS error measured on open ground (second session, 12 satellites, HDOP 0.55):
slow wander about 1.6 m per axis, correlation time about 60 s, 1-s step noise about 0.1 m."""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import waypoint_sim as w
BASE = {'tau_flight': 2.0, 'kf_qa': 2.0, 'vel_aid': True}
OPEN = dict(gps_white=0.1, gps_ou_sigma=1.6, gps_ou_tau=60.0)
CASES = {'O5_open_ground_5Hz': dict(BASE, gps_rate=5.0, **OPEN),
         'O1_open_ground_1Hz': dict(BASE, gps_rate=1.0, **OPEN)}
def job(a):
    name, seed = a
    r = w.simulate(seed, params=CASES[name]); mt, _ = w.metrics(r)
    mt['seed'] = seed; mt['case'] = name; return mt
if __name__ == '__main__':
    jobs = [(n, s) for n in CASES for s in range(1, 11)]
    with Pool(2) as p: out = p.map(job, jobs)
    json.dump(out, open('mc_open.json', 'w'))
    for n in CASES:
        o = [x for x in out if x['case'] == n]
        ok = [x for x in o if x['n_wp'] == 4 and x['max_tilt'] < 45 and x['land_err'] < 20]
        f = lambda k: (np.mean([x[k] for x in ok]), np.std([x[k] for x in ok])) if ok else (float('nan'),) * 2
        wm = [m for x in ok for m in x['wp_miss']]
        print(n, 'completed %d/10' % len(ok), 'xtrack %.1f+-%.1f' % f('xtrack_rms'), 'wp miss mean %.1f max %.1f' % (np.mean(wm), max(wm)), 'land %.1f+-%.1f' % f('land_err'))
