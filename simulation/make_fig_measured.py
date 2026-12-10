import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import waypoint_sim as w
from run_measured import CASES
res = json.load(open('mc_measured.json'))
names = ['A_assumed_gps_5Hz', 'M5_measured_error_5Hz', 'M1_measured_gps_1Hz']
lab = {'A_assumed_gps_5Hz': 'Assumed GPS\n(2.5 m, 5 Hz)', 'M5_measured_error_5Hz': 'Measured error\n5 Hz GPS', 'M1_measured_gps_1Hz': 'Measured error\n1 Hz GPS (M8N default)'}
col = {'A_assumed_gps_5Hz': '#1f77b4', 'M5_measured_error_5Hz': '#2ca02c', 'M1_measured_gps_1Hz': '#d6336c'}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
wps = w.PARAMS['waypoints']; wp = np.array([(0, 0)] + list(wps))
for n in names[:2]:
    r = w.simulate(1, params=CASES[n]); _, c = w.metrics(r)
    ax[0].plot(c['x'], c['y'], color=col[n], lw=1.4, label=lab[n].replace('\n', ' '))
ax[0].plot(wp[:, 0], wp[:, 1], 'k--', lw=0.8)
for p in wps:
    ax[0].add_patch(plt.Circle(p, 3, fill=False, color='k', lw=0.8))
ax[0].set_aspect('equal'); ax[0].set_xlabel('East (m)'); ax[0].set_ylabel('North (m)'); ax[0].grid(alpha=0.3)
ax[0].set_title('Top view, one run (seed 1)'); ax[0].legend(fontsize=8, loc='lower right')
def ok(o): return [x for x in o if x['n_wp'] == 4 and x['max_tilt'] < 45 and x['land_err'] < 20]
for j, (key, title) in enumerate((('xtrack_rms', 'Cross-track error RMS (m)'), ('land_err', 'Landing error (m)'))):
    a = ax[j + 1]
    for i, n in enumerate(names):
        o = [x for x in res if x['case'] == n]; g = ok(o)
        v = [x[key] for x in g]
        a.bar(i, np.mean(v) if v else 0, yerr=np.std(v) if v else 0, color=col[n], capsize=4)
        a.text(i, (np.mean(v) if v else 0) + (np.std(v) if v else 0) + 0.3, '%d/10 done' % len(g), ha='center', fontsize=8)
    a.set_xticks(range(3)); a.set_xticklabels([lab[n] for n in names], fontsize=8); a.set_title(title); a.grid(alpha=0.3, axis='y')
fig.tight_layout(); fig.savefig('fig_sim_gps_measured.png', dpi=130)
