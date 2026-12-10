"""Waypoint mission with the GPS error measured in the outdoor static test (M8N, 1 Hz).
Measured (after 5 min settling): slow wander about 3.3 m per axis (east 4.5 m, north 1.1 m),
correlation time about 70 s, 1-s step noise about 0.2 m."""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import waypoint_sim as w

BASE = {'tau_flight': 2.0, 'kf_qa': 2.0, 'vel_aid': True}
MEAS = dict(gps_white=0.15, gps_ou_sigma=3.3, gps_ou_tau=70.0)
CASES = {
    'A_assumed_gps_5Hz': BASE,
    'M1_measured_gps_1Hz': dict(BASE, gps_rate=1.0, **MEAS),
    'M5_measured_error_5Hz': dict(BASE, gps_rate=5.0, **MEAS),
    'M1_measured_gps_1Hz_accept6m': dict(BASE, gps_rate=1.0, **MEAS),
}
SEEDS = list(range(1, 11))

def job(a):
    name, seed = a
    r = w.simulate(seed, params=CASES[name]); mt, _ = w.metrics(r)
    mt['z_cut'] = r['z_cut']; mt['seed'] = seed; mt['case'] = name
    return mt

if __name__ == '__main__':
    names = [n for n in CASES if 'accept6m' not in n]
    jobs = [(n, s) for n in names for s in SEEDS]
    with Pool(2) as p: out = p.map(job, jobs)
    json.dump(out, open('mc_measured.json', 'w'))
    for n in names:
        o = [x for x in out if x['case'] == n]
        ok = [x for x in o if x['n_wp'] == 4 and x['max_tilt'] < 45 and x['land_err'] < 20]
        f = lambda k: (np.mean([x[k] for x in ok]), np.std([x[k] for x in ok])) if ok else (float('nan'),) * 2
        wm = [m for x in ok for m in x['wp_miss']]
        print(n, 'completed %d/10' % len(ok), 'xtrack %.1f+-%.1f' % f('xtrack_rms'),
              'wp miss mean %.1f max %.1f' % (np.mean(wm) if wm else float('nan'), max(wm) if wm else float('nan')),
              'land %.1f+-%.1f' % f('land_err'), 'alt %.2f' % f('alt_rms')[0],
              'maxtilt %.0f' % f('max_tilt')[0], 'time %.0f' % f('mission_t')[0])
