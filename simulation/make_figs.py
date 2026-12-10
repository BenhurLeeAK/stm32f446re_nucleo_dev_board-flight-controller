import sys, json, math
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import waypoint_sim as w
R2D=w.R2D
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
C={'true':'#1f4e9c','est':'#d9822b','acc':'#8c8c8c','gyro':'#b33a3a','fused':'#2b8a5a'}
BASE={'tau_flight':2.0,'kf_qa':2.0,'vel_aid':True}
r=w.simulate(1,params=BASE); mt,c=w.metrics(r)
P=r['params']; wps=P['waypoints']; t0=r['t_flight0']
t=c['t']-t0
def shade(ax):
    ph=c['phase']; names={1:'takeoff',2:'cruise',3:'landing'}
    for k,col in ((1,'#eef3fb'),(2,'#ffffff'),(3,'#fbf1e6')):
        idx=np.where(ph==k)[0]
        if len(idx): ax.axvspan(t[idx[0]],t[idx[-1]],color=col,zorder=0)
# Fig 1 top view
fig,ax=plt.subplots(figsize=(6,5.4))
ax.plot(c['x'],c['y'],color=C['true'],lw=2,label='true path')
ax.plot(c['ex'],c['ey'],color=C['est'],lw=1.2,ls='--',label='estimated path (GPS + IMU filter)')
for i,(x,y) in enumerate(wps,1):
    ax.add_patch(plt.Circle((x,y),P['accept'],fill=False,color='#555',lw=1))
    ax.plot(x,y,'o',color='#333',ms=4)
    ax.annotate(f'WP{i}',(x,y),textcoords='offset points',xytext=(7,6),fontsize=9)
ax.plot(0,0,'s',color='k',ms=6); ax.annotate('home / landing',(0,0),textcoords='offset points',xytext=(8,-14),fontsize=9)
ax.annotate('',xy=(14,-6),xytext=(2,-12),arrowprops=dict(arrowstyle='->',color='#777'))
ax.text(15,-8,'mean wind 2.2 m/s',fontsize=8.5,color='#555')
ax.set_aspect('equal'); ax.set_xlabel('East (m)'); ax.set_ylabel('North (m)')
ax.set_title('Simulated mission: 4 waypoints, take-off and landing',fontsize=11)
ax.legend(loc='upper right',fontsize=8.5,frameon=False); ax.set_xlim(-8,52); ax.set_ylim(-14,52)
fig.tight_layout(); fig.savefig('fig_sim_path.png'); plt.close(fig)
# Fig 2 altitude
fig,ax=plt.subplots(figsize=(7,3.2)); shade(ax)
ax.plot(t,c['z'],color=C['true'],lw=2,label='true altitude')
ax.plot(t,c['ez'],color=C['est'],lw=1,ls='--',label='estimated (barometer + accelerometer)')
ax.axhline(P['cruise_alt'],color='#555',lw=.8,ls=':'); ax.text(t[-1]*.62,P['cruise_alt']+.6,'target 15 m',fontsize=8.5,color='#555')
ax.set_xlabel('time since take-off (s)'); ax.set_ylabel('altitude (m)'); ax.set_xlim(0,t[-1])
ax.set_title('Altitude hold: take-off, cruise, landing',fontsize=11); ax.legend(loc='center right',fontsize=8.5,frameon=False)
fig.tight_layout(); fig.savefig('fig_sim_alt.png'); plt.close(fig)
# Fig 3 attitude estimation
fig,axs=plt.subplots(2,1,figsize=(7,5),sharex=True)
for ax,(tr,es,ac,gy,nm) in zip(axs,((c['phi'],c['ephi'],c['aphi'],c['gphi'],'roll'),(c['th'],c['eth'],c['ath'],c['gth'],'pitch'))):
    shade(ax)
    ax.plot(t,gy*R2D,color=C['gyro'],lw=.9,label='gyro only (drifts)')
    ax.plot(t,ac*R2D,color=C['acc'],lw=.7,alpha=.9,label='accelerometer only')
    ax.plot(t,tr*R2D,color=C['true'],lw=2,label='true')
    ax.plot(t,es*R2D,color=C['fused'],lw=1.2,ls='--',label='fused (complementary filter)')
    ax.set_ylabel(nm+' (deg)'); ax.set_ylim(-30,40)
axs[0].legend(ncol=2,fontsize=8,frameon=False,loc='upper left'); axs[1].set_xlabel('time since take-off (s)'); axs[0].set_xlim(0,t[-1])
axs[0].set_title('Attitude estimation during the flight',fontsize=11)
fig.tight_layout(); fig.savefig('fig_sim_att.png'); plt.close(fig)
# Fig 4 errors
legs=[]; prev=(0,0)
for q in wps: legs.append((prev,q)); prev=q
xt=np.full(len(t),np.nan)
for i in np.where(c['phase']==2)[0]:
    wi=min(int(c['wp'][i]),3); (x0,y0),(x1,y1)=legs[wi]; dx,dy=x1-x0,y1-y0
    s=max(0,min(1,((c['x'][i]-x0)*dx+(c['y'][i]-y0)*dy)/(dx*dx+dy*dy))); xt[i]=math.hypot(c['x'][i]-x0-s*dx,c['y'][i]-y0-s*dy)
perr=np.hypot(c['ex']-c['x'],c['ey']-c['y'])
fig,axs=plt.subplots(2,1,figsize=(7,4.6),sharex=True)
shade(axs[0]); shade(axs[1])
axs[0].plot(t,xt,color=C['true'],lw=1.5); axs[0].set_ylabel('cross-track error (m)')
axs[0].set_title('Path error and position-estimate error',fontsize=11)
axs[1].plot(t,perr,color=C['est'],lw=1.5); axs[1].set_ylabel('position estimate error (m)'); axs[1].set_xlabel('time since take-off (s)'); axs[1].set_xlim(0,t[-1])
fig.tight_layout(); fig.savefig('fig_sim_err.png'); plt.close(fig)
# Fig 5 cases
cases=[('A: flight-tuned filter, velocity aid',BASE),('B: bench filter (tau 0.5 s) in flight',dict(BASE,tau_flight=0.5,vel_aid=False)),('C: flight tau 2 s, no velocity aid',dict(BASE,vel_aid=False))]
fig,axs=plt.subplots(1,3,figsize=(11,3.8))
for ax,(nm,pp) in zip(axs,cases):
    rr=w.simulate(1,params=pp); m2,c2=w.metrics(rr)
    ax.plot(c2['x'],c2['y'],color=C['true'],lw=1.4)
    for q in wps: ax.add_patch(plt.Circle(q,3,fill=False,color='#555',lw=.8))
    ax.set_aspect('equal'); ax.set_title(nm,fontsize=8.8)
    if nm.startswith('B'): ax.set_xlim(-60,200); ax.set_ylim(-60,120)
    else: ax.set_xlim(-8,52); ax.set_ylim(-14,52)
    ax.set_xlabel('East (m)')
axs[0].set_ylabel('North (m)')
fig.tight_layout(); fig.savefig('fig_sim_cases.png'); plt.close(fig)
json.dump({k:(v if not isinstance(v,float) or not math.isnan(v) else None) for k,v in mt.items()},open('main_metrics.json','w'),indent=1)
print(json.dumps(mt,indent=1)); print('arrivals',r['arrivals']); print('z_cut',r['z_cut'],'home',r['home'])
