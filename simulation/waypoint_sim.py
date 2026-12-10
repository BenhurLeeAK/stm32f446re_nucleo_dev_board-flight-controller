#!/usr/bin/env python3
"""
Autonomous waypoint navigation simulation for the STM32 flight controller project.

Chain that is simulated (same blocks as the system flow diagram in the report):
  true quadrotor (6-DOF, wind) -> noisy sensors (MPU6050, BMP280, GPS, compass)
  -> estimators (complementary filter for roll/pitch, compass-aided yaw,
     position/velocity Kalman filter with GPS + barometer)
  -> waypoint navigation -> cascaded PID -> X-frame motor mixer -> motors.

Noise values for the IMU and barometer come from the bench tests (see PARAMS comments).
The GPS error used in the main run is an assumed value (5 Hz, about 2.5 m); the measured NEO-M8N error
is used in run_measured.py and run_open.py.

Run:  python3 waypoint_sim.py            (main run, figures, Monte Carlo)
"""
import math
import random
import sys
import json

G = 9.81
DT = 0.005                    # 200 Hz inner loop (IMU rate)
D2R = math.pi / 180.0
R2D = 180.0 / math.pi

PARAMS = dict(
    # airframe (typical 450 mm quad, assumed)
    m=1.2, Ix=0.012, Iy=0.012, Iz=0.022,
    arm=0.225, kM=0.016, fmax=7.0, tau_m=0.03,
    kd=0.25,                                   # linear drag N per m/s
    wind=(2.0, 1.0), gust_sigma=0.8, gust_tau=3.0,
    # IMU: accel noise 0.0025 g gives about 0.14 deg of angle noise, as measured at rest
    acc_sigma=0.0025 * G,
    vib_sigma=0.02 * G,                        # motor vibration on the accelerometer (assumed)
    gyro_sigma=0.1 * D2R, gyro_bias=0.3 * D2R,
    # barometer: 12.5 cm noise and -0.114 m/min drift, as measured
    baro_sigma=0.125, baro_drift=-0.114 / 60.0, baro_rate=25.0,
    # GPS (NEO-M8N, assumed value for the main run): 5 Hz, ~2.5 m CEP made of slow + white error
    gps_rate=5.0, gps_white=0.5, gps_ou_sigma=1.5, gps_ou_tau=30.0, gps_scale=1.0,
    mag_sigma=2.0 * D2R, mag_rate=50.0,
    # filters
    kf_qa=1.0, vel_aid=True, aid_win=1.0, tau=0.5, tau_flight=5.0, gate=(0.8, 1.2), tau_yaw=2.0,
    # mission
    cruise_alt=15.0, accept=3.0, vmax=5.0,
    waypoints=[(40.0, 0.0), (40.0, 40.0), (0.0, 40.0), (0.0, 0.0)],   # (east, north) metres
)


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def rot(phi, th, psi):
    """Rotation matrix body->world, ZYX (yaw, pitch, roll), x fwd, y left, z up."""
    cf, sf = math.cos(phi), math.sin(phi)
    ct, st = math.cos(th), math.sin(th)
    cp, sp = math.cos(psi), math.sin(psi)
    return ((cp * ct, cp * st * sf - sp * cf, cp * st * cf + sp * sf),
            (sp * ct, sp * st * sf + cp * cf, sp * st * cf - cp * sf),
            (-st, ct * sf, ct * cf))


def mat_vec(R, v):
    return tuple(R[i][0] * v[0] + R[i][1] * v[1] + R[i][2] * v[2] for i in range(3))


def matT_vec(R, v):
    return tuple(R[0][i] * v[0] + R[1][i] * v[1] + R[2][i] * v[2] for i in range(3))


class KF1:
    """Position/velocity Kalman filter for one axis, accel as input."""

    def __init__(self, x0, p_x, p_v, q_acc):
        self.x, self.v = x0, 0.0
        self.Pxx, self.Pxv, self.Pvv = p_x, 0.0, p_v
        self.q = q_acc

    def predict(self, a, dt):
        self.x += self.v * dt + 0.5 * a * dt * dt
        self.v += a * dt
        q2 = self.q * self.q
        Pxx = self.Pxx + dt * (2 * self.Pxv + dt * self.Pvv) + q2 * dt ** 4 / 4
        Pxv = self.Pxv + dt * self.Pvv + q2 * dt ** 3 / 2
        Pvv = self.Pvv + q2 * dt * dt
        self.Pxx, self.Pxv, self.Pvv = Pxx, Pxv, Pvv

    def update(self, z, R):
        S = self.Pxx + R
        kx, kv = self.Pxx / S, self.Pxv / S
        y = z - self.x
        self.x += kx * y
        self.v += kv * y
        Pxx = (1 - kx) * self.Pxx
        Pxv = (1 - kx) * self.Pxv
        Pvv = self.Pvv - kv * self.Pxv
        self.Pxx, self.Pxv, self.Pvv = Pxx, Pxv, Pvv


def simulate(seed=1, params=None, log_dt=0.05, t_max=220.0):
    P = dict(PARAMS)
    if params:
        P.update(params)
    rnd = random.Random(seed)
    gauss = rnd.gauss

    m = P['m']
    d = P['arm'] / math.sqrt(2)
    # ---------------- truth state ----------------
    pos = [0.0, 0.0, 0.0]
    vel = [0.0, 0.0, 0.0]
    phi = th = 0.0
    psi = 0.0
    p = q = r = 0.0
    f_act = [0.0] * 4
    gust = [0.0, 0.0]
    # ---------------- sensor state ----------------
    gbias = [gauss(0, P['gyro_bias']) for _ in range(3)]
    gps_err = [gauss(0, P['gps_ou_sigma'] * P['gps_scale']) for _ in range(2)]
    # ---------------- estimator state ----------------
    ephi = eth = epsi = 0.0                    # complementary filter
    gphi = gth = 0.0                           # gyro-only comparison
    aphi = ath = 0.0                           # accel-only comparison
    att_init = False
    kfE = kfN = kfU = None
    home = [0.0, 0.0]
    home_acc = []
    baro_zero = []
    # control state
    ivx = ivy = ivz = 0.0
    irp = [0.0, 0.0, 0.0]
    ang_cmd = [0.0, 0.0]
    T_cmd = 0.0
    yaw_cmd = 0.0
    # mission state
    phase = 'preflight'
    wp_i = 0
    t_flight0 = None
    arrivals = []
    log = []
    gps_next = 0.0
    baro_next = 0.0
    mag_next = 0.0
    last_gps = None
    last_baro = None
    last_mag = None
    t = 0.0
    n = 0
    outer_div = 4
    vhist = []
    a_kin = (0.0, 0.0, 0.0)
    land_done_t = None
    z_cut = float('nan')
    while t < t_max:
        # ---------- wind gusts ----------
        for k in range(2):
            gust[k] += -gust[k] / P['gust_tau'] * DT + P['gust_sigma'] * math.sqrt(2 * DT / P['gust_tau']) * gauss(0, 1)
        wind = (P['wind'][0] + gust[0], P['wind'][1] + gust[1], 0.0)

        # ---------- truth dynamics ----------
        R = rot(phi, th, psi)
        Ttot = sum(f_act)
        thrust_w = mat_vec(R, (0.0, 0.0, Ttot))
        drag = (-P['kd'] * (vel[0] - wind[0]), -P['kd'] * (vel[1] - wind[1]), -P['kd'] * vel[2])
        F = (thrust_w[0] + drag[0], thrust_w[1] + drag[1], thrust_w[2] + drag[2])
        acc = (F[0] / m, F[1] / m, F[2] / m - G)
        f_spec_b = matT_vec(R, (F[0] / m, F[1] / m, F[2] / m))      # what an ideal accelerometer reads
        on_ground = pos[2] <= 0.0 and vel[2] <= 0.0 and acc[2] <= 0.0
        if on_ground:
            pos[2] = 0.0
            vel = [0.0, 0.0, 0.0]
            p = q = r = 0.0
            phi = th = 0.0
            f_spec_b = (0.0, 0.0, G)
        else:
            for k in range(3):
                vel[k] += acc[k] * DT
                pos[k] += vel[k] * DT
            f1, f2, f3, f4 = f_act
            tx = d * (-f1 - f2 + f3 + f4)
            ty = d * (-f1 + f2 + f3 - f4)
            tz = P['kM'] * (-f1 + f2 - f3 + f4)
            p += (tx + (P['Iy'] - P['Iz']) * q * r) / P['Ix'] * DT
            q += (ty + (P['Iz'] - P['Ix']) * p * r) / P['Iy'] * DT
            r += (tz + (P['Ix'] - P['Iy']) * p * q) / P['Iz'] * DT
            cth = max(math.cos(th), 0.2)
            dphi = p + (q * math.sin(phi) + r * math.cos(phi)) * math.tan(th)
            dth = q * math.cos(phi) - r * math.sin(phi)
            dpsi = (q * math.sin(phi) + r * math.cos(phi)) / cth
            phi += dphi * DT
            th += dth * DT
            psi = wrap(psi + dpsi * DT)
            if pos[2] < 0.0:
                pos[2] = 0.0
                vel[2] = max(vel[2], 0.0)
        # motor lag
        # (commands are applied below, lag applied each step)

        # ---------- sensors ----------
        gp = p + gbias[0] + gauss(0, P['gyro_sigma'])
        gq = q + gbias[1] + gauss(0, P['gyro_sigma'])
        gr = r + gbias[2] + gauss(0, P['gyro_sigma'])
        sig = P['acc_sigma']
        vib = P['vib_sigma']
        fa = tuple(f_spec_b[k] + gauss(0, sig) + gauss(0, vib) for k in range(3))

        # ---------- attitude estimator (200 Hz) ----------
        fn = math.sqrt(fa[0] ** 2 + fa[1] ** 2 + fa[2] ** 2)
        phi_acc_raw = math.atan2(fa[1], fa[2])
        th_acc_raw = math.atan2(-fa[0], math.sqrt(fa[1] ** 2 + fa[2] ** 2))
        fc = fa
        if P['vel_aid'] and phase in ('takeoff', 'cruise', 'land'):
            ak = matT_vec(rot(ephi, eth, epsi), a_kin)       # kinematic acceleration seen in the body frame
            fc = (fa[0] - ak[0], fa[1] - ak[1], fa[2] - ak[2])
        phi_acc = math.atan2(fc[1], fc[2])
        th_acc = math.atan2(-fc[0], math.sqrt(fc[1] ** 2 + fc[2] ** 2))
        if not att_init:
            ephi, eth = phi_acc, th_acc
            gphi, gth = phi_acc, th_acc
            att_init = True
            epsi = 0.0
        else:
            tau_eff = P['tau'] if phase == 'preflight' else P['tau_flight']
            alpha = tau_eff / (tau_eff + DT)
            tt = math.tan(clamp(eth, -1.3, 1.3))
            dphi_e = gp + (gq * math.sin(ephi) + gr * math.cos(ephi)) * tt
            dth_e = gq * math.cos(ephi) - gr * math.sin(ephi)
            cth_e = max(math.cos(eth), 0.2)
            dpsi_e = (gq * math.sin(ephi) + gr * math.cos(ephi)) / cth_e
            ephi_g = ephi + dphi_e * DT
            eth_g = eth + dth_e * DT
            if P['gate'][0] * G <= fn <= P['gate'][1] * G:
                ephi = alpha * ephi_g + (1 - alpha) * phi_acc
                eth = alpha * eth_g + (1 - alpha) * th_acc
            else:
                ephi, eth = ephi_g, eth_g
            epsi = wrap(epsi + dpsi_e * DT)
            # gyro-only comparison
            tg = math.tan(clamp(gth, -1.3, 1.3))
            gphi += (gp + (gq * math.sin(gphi) + gr * math.cos(gphi)) * tg) * DT
            gth += (gq * math.cos(gphi) - gr * math.sin(gphi)) * DT
        aphi, ath = phi_acc_raw, th_acc_raw
        # compass (50 Hz): pulls the yaw estimate
        if t >= mag_next:
            mag_next += 1.0 / P['mag_rate']
            psi_mag = wrap(psi + gauss(0, P['mag_sigma']))
            dtm = 1.0 / P['mag_rate']
            ay = P['tau_yaw'] / (P['tau_yaw'] + dtm)
            epsi = wrap(epsi + (1 - ay) * wrap(psi_mag - epsi))

        # ---------- GPS / baro measurements ----------
        gps_meas = None
        baro_meas = None
        if t >= gps_next:
            gps_next += 1.0 / P['gps_rate']
            dtg = 1.0 / P['gps_rate']
            for k in range(2):
                gps_err[k] += -gps_err[k] / P['gps_ou_tau'] * dtg + \
                    P['gps_ou_sigma'] * P['gps_scale'] * math.sqrt(2 * dtg / P['gps_ou_tau']) * gauss(0, 1)
            gps_meas = (pos[0] + gps_err[0] + gauss(0, P['gps_white'] * P['gps_scale']),
                        pos[1] + gps_err[1] + gauss(0, P['gps_white'] * P['gps_scale']))
        if t >= baro_next:
            baro_next += 1.0 / P['baro_rate']
            baro_meas = pos[2] + P['baro_drift'] * t + gauss(0, P['baro_sigma'])

        # ---------- position estimator ----------
        Rest = rot(ephi, eth, epsi)
        aw = mat_vec(Rest, fa)
        aw = (aw[0], aw[1], aw[2] - G)
        if phase == 'preflight':
            if gps_meas:
                home_acc.append(gps_meas)
            if baro_meas is not None:
                baro_zero.append(baro_meas)
            if t > 2.0:
                home = [sum(a[0] for a in home_acc) / len(home_acc), sum(a[1] for a in home_acc) / len(home_acc)]
                bz = sum(baro_zero) / len(baro_zero)
                home.append(bz)
                qa = P['kf_qa']
                kfE = KF1(0.0, 4.0, 1.0, qa)
                kfN = KF1(0.0, 4.0, 1.0, qa)
                kfU = KF1(0.0, 0.1, 1.0, qa)
                phase = 'takeoff'
                t_flight0 = t
        else:
            kfE.predict(aw[0], DT)
            kfN.predict(aw[1], DT)
            kfU.predict(aw[2], DT)
            if gps_meas:
                Rg = (P['gps_white'] ** 2 + P['gps_ou_sigma'] ** 2) * P['gps_scale'] ** 2
                kfE.update(gps_meas[0] - home[0], Rg)
                kfN.update(gps_meas[1] - home[1], Rg)
            if baro_meas is not None:
                kfU.update(baro_meas - home[2], P['baro_sigma'] ** 2)

        # ---------- navigation + outer control (50 Hz) ----------
        if phase != 'preflight' and n % outer_div == 0:
            dto = DT * outer_div
            ex, ey, ez = kfE.x, kfN.x, kfU.x
            vhist.append((kfE.v, kfN.v, kfU.v))
            nwin = int(P['aid_win'] / dto)
            if len(vhist) > nwin:
                v0 = vhist[-nwin - 1]
                a_kin = ((kfE.v - v0[0]) / P['aid_win'], (kfN.v - v0[1]) / P['aid_win'], (kfU.v - v0[2]) / P['aid_win'])
                del vhist[:len(vhist) - nwin - 1]
            tx_, ty_ = 0.0, 0.0
            alt_t = P['cruise_alt']
            vmax = P['vmax']
            if phase == 'takeoff':
                tx_, ty_ = 0.0, 0.0
                vmax = 1.0
                if ez > P['cruise_alt'] - 1.0:
                    phase = 'cruise'
            if phase == 'cruise':
                tx_, ty_ = P['waypoints'][wp_i]
            if phase == 'land':
                tx_, ty_ = P['waypoints'][-1]
                vmax = 1.5
            if phase == 'cruise':
                dE, dN = tx_ - ex, ty_ - ey
                dist = math.hypot(dE, dN)
                if dist < P['accept']:
                    arrivals.append(dict(wp=wp_i + 1, t=t - t_flight0, est_dist=dist,
                                         true_miss=math.hypot(tx_ - pos[0], ty_ - pos[1])))
                    wp_i += 1
                    if wp_i >= len(P['waypoints']):
                        phase = 'land'
                        wp_i = len(P['waypoints']) - 1
            dE, dN = tx_ - ex, ty_ - ey
            dist = math.hypot(dE, dN)
            sp = min(vmax, 0.6 * dist)
            if dist > 1e-6:
                vdE, vdN = sp * dE / dist, sp * dN / dist
            else:
                vdE = vdN = 0.0
            if phase in ('takeoff',):
                vdE = vdN = 0.0
                alt_t = P['cruise_alt']
            # yaw: point along travel direction while far from target
            if phase == 'cruise' and dist > 6.0:
                yaw_cmd = math.atan2(dN, dE)
            elif phase == 'takeoff':
                yaw_cmd = 0.0
            # velocity PI -> desired horizontal acceleration
            evx, evy = vdE - kfE.v, vdN - kfN.v
            ivx = clamp(ivx + evx * dto, -2.0, 2.0)
            ivy = clamp(ivy + evy * dto, -2.0, 2.0)
            aE = clamp(2.0 * evx + 0.5 * ivx, -3.0, 3.0)
            aN = clamp(2.0 * evy + 0.5 * ivy, -3.0, 3.0)
            cy, sy = math.cos(epsi), math.sin(epsi)
            axb = cy * aE + sy * aN
            ayb = -sy * aE + cy * aN
            ang_cmd[1] = clamp(math.atan2(axb, G), -25 * D2R, 25 * D2R)          # pitch (+ = accelerate forward)
            ang_cmd[0] = clamp(math.atan2(-ayb, G), -25 * D2R, 25 * D2R)         # roll (+ = accelerate right)
            # altitude: P -> velocity PI -> thrust
            vz_des = clamp(1.0 * (alt_t - ez), -2.0, 2.5)
            if phase == 'land':
                vz_des = -1.0 if ez > 1.5 else -0.6
            evz = vz_des - kfU.v
            ivz = clamp(ivz + evz * dto, -3.0, 3.0)
            az = clamp(3.0 * evz + 1.0 * ivz, -4.0, 6.0)
            T_cmd = m * (G + az) / max(math.cos(ephi) * math.cos(eth), 0.6)
            T_cmd = clamp(T_cmd, 0.0, 4 * P['fmax'] * 0.95)
            if phase == 'land' and ez < 0.15:
                T_cmd = 0.0
                phase = 'landed'
                land_done_t = t
                z_cut = pos[2]

        # ---------- inner loop (200 Hz): angle P -> rate PI -> torque ----------
        if phase in ('takeoff', 'cruise', 'land'):
            rate_cmd = [8.0 * (ang_cmd[0] - ephi), 8.0 * (ang_cmd[1] - eth),
                        2.5 * wrap(yaw_cmd - epsi)]
            rate_cmd[2] = clamp(rate_cmd[2], -1.0, 1.0)
            meas = [gp, gq, gr]
            tq = []
            gains = ((0.30, 0.40), (0.30, 0.40), (0.35, 0.20))
            for k in range(3):
                e = rate_cmd[k] - meas[k]
                irp[k] = clamp(irp[k] + e * DT, -0.5, 0.5)
                tq.append(gains[k][0] * e + gains[k][1] * irp[k])
            tx_c, ty_c, tz_c = tq
            # X-frame mixer: M1 front-right, M2 rear-right, M3 rear-left, M4 front-left
            base = T_cmd / 4.0
            a_r = tx_c / (4 * d)
            a_p = ty_c / (4 * d)
            a_y = tz_c / (4 * P['kM'])
            cmd = [base - a_r - a_p - a_y,
                   base - a_r + a_p + a_y,
                   base + a_r + a_p - a_y,
                   base + a_r - a_p + a_y]
            cmd = [clamp(c, 0.0, P['fmax']) for c in cmd]
        else:
            cmd = [0.0] * 4
        for k in range(4):
            f_act[k] += (cmd[k] - f_act[k]) * DT / P['tau_m']

        # ---------- logging ----------
        if n % int(round(log_dt / DT)) == 0:
            if kfE:
                est = (kfE.x, kfN.x, kfU.x, kfE.v, kfN.v, kfU.v)
            else:
                est = (0, 0, 0, 0, 0, 0)
            log.append((t, pos[0], pos[1], pos[2], vel[0], vel[1], vel[2],
                        phi, th, psi, ephi, eth, epsi, gphi, gth, aphi, ath,
                        est[0], est[1], est[2], est[3], est[4], est[5],
                        T_cmd, ang_cmd[0], ang_cmd[1],
                        {'preflight': 0, 'takeoff': 1, 'cruise': 2, 'land': 3, 'landed': 4}[phase],
                        wp_i))
        n += 1
        t += DT
        if phase == 'landed' and t - land_done_t > 3.0:
            break
    return dict(log=log, arrivals=arrivals, params=P, t_flight0=t_flight0, t_end=t, land_t=land_done_t,
                final_true=(pos[0], pos[1], pos[2]), home=home, z_cut=z_cut)


COLS = ['t', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'phi', 'th', 'psi', 'ephi', 'eth', 'epsi', 'gphi', 'gth', 'aphi', 'ath',
        'ex', 'ey', 'ez', 'evx', 'evy', 'evz', 'T', 'phic', 'thc', 'phase', 'wp']


def metrics(res):
    import numpy as np
    A = np.array(res['log'], dtype=float)
    c = {k: A[:, i] for i, k in enumerate(COLS)}
    wps = res['params']['waypoints']
    cr = c['phase'] == 2
    out = {}
    # cross-track error vs the straight legs (home -> wp1 -> ... -> wp4)
    legs = []
    prev = (0.0, 0.0)
    for w in wps:
        legs.append((prev, w))
        prev = w
    xt = []
    for i in np.where(cr)[0]:
        wi = int(c['wp'][i])
        wi = min(wi, len(legs) - 1)
        (x0, y0), (x1, y1) = legs[wi]
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        s = max(0.0, min(1.0, ((c['x'][i] - x0) * dx + (c['y'][i] - y0) * dy) / L2))
        px, py = x0 + s * dx, y0 + s * dy
        xt.append(math.hypot(c['x'][i] - px, c['y'][i] - py))
    xt = np.array(xt)
    out['xtrack_rms'] = float(np.sqrt(np.mean(xt ** 2))) if len(xt) else float('nan')
    out['xtrack_max'] = float(xt.max()) if len(xt) else float('nan')
    out['alt_rms'] = float(np.sqrt(np.mean((c['z'][cr] - res['params']['cruise_alt']) ** 2)))
    out['alt_max_dev'] = float(np.max(np.abs(c['z'][cr] - res['params']['cruise_alt'])))
    fl = c['phase'] >= 1
    out['roll_err_rms'] = float(np.sqrt(np.mean((c['ephi'][fl] - c['phi'][fl]) ** 2)) * R2D)
    out['pitch_err_rms'] = float(np.sqrt(np.mean((c['eth'][fl] - c['th'][fl]) ** 2)) * R2D)
    out['roll_gyro_rms'] = float(np.sqrt(np.mean((c['gphi'][fl] - c['phi'][fl]) ** 2)) * R2D)
    out['pitch_gyro_rms'] = float(np.sqrt(np.mean((c['gth'][fl] - c['th'][fl]) ** 2)) * R2D)
    out['roll_acc_rms'] = float(np.sqrt(np.mean((c['aphi'][fl] - c['phi'][fl]) ** 2)) * R2D)
    out['pitch_acc_rms'] = float(np.sqrt(np.mean((c['ath'][fl] - c['th'][fl]) ** 2)) * R2D)
    yawerr = np.array([wrap(a - b) for a, b in zip(c['epsi'][fl], c['psi'][fl])])
    out['yaw_err_rms'] = float(np.sqrt(np.mean(yawerr ** 2)) * R2D)
    out['max_tilt'] = float(np.max(np.maximum(np.abs(c['phi']), np.abs(c['th']))) * R2D)
    out['max_speed'] = float(np.max(np.hypot(c['vx'], c['vy'])))
    out['pos_err_rms'] = float(np.sqrt(np.mean((c['ex'][cr] - c['x'][cr]) ** 2 + (c['ey'][cr] - c['y'][cr]) ** 2)))
    out['land_err'] = float(math.hypot(res['final_true'][0], res['final_true'][1]))
    out['n_wp'] = len(res['arrivals'])
    out['mission_t'] = float(res['land_t'] - res['t_flight0']) if res['land_t'] else float('nan')
    out['wp_miss'] = [a['true_miss'] for a in res['arrivals']]
    out['wp_t'] = [a['t'] for a in res['arrivals']]
    return out, c


if __name__ == '__main__':
    r = simulate(1)
    mt, c = metrics(r)
    print(json.dumps(mt, indent=1))
