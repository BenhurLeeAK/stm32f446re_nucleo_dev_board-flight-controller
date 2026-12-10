#!/usr/bin/env python3
"""
GPS static accuracy and GPS + barometer altitude fusion, from the dashboard CSV (Download CSV).
Needs:  pip install numpy matplotlib

  python analyze_gps.py static fc_log.csv    board fixed outdoors, 10 min or more, GPS fix = 1
  python analyze_gps.py fusion fc_log.csv    same log: baro alone, GPS alone and fused altitude
  optional 3rd argument = seconds after the first fix to ignore, e.g.  static fc_log.csv 300

Columns used: t_ms, alt_baro_m, gps_fix, sats, lat, lon, gps_alt_m, speed_kmh, hdop (hdop optional).
The dashboard saves one row about every 100 ms, but the GPS updates once a second, so only rows
where the GPS position changed are used (one row per GPS fix).
Writes PNG figures and a *_metrics.txt next to the CSV.
"""
import sys, os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R_EARTH = 6371000.0
C = {"gps": "#d6336c", "baro": "#1f77b4", "fused": "#2ca02c"}


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        sys.exit("ERROR: %s has no data rows." % path)
    head = rows[0]
    need = ["t_ms", "alt_baro_m", "gps_fix", "sats", "lat", "lon", "gps_alt_m"]
    for n in need:
        if n not in head:
            sys.exit("ERROR: column %s missing: is this a dashboard CSV?" % n)
    d = {}
    for i, h in enumerate(head):
        v = []
        for r in rows[1:]:
            try:
                v.append(float(r[i]))
            except (ValueError, IndexError):
                v.append(np.nan)
        d[h] = np.array(v)
    if "hdop" not in d:
        d["hdop"] = np.full_like(d["t_ms"], np.nan)
    return d


def gps_epochs(d, skip=0.0):
    """one row per second with a valid fix; skip = seconds after the first fix to ignore (GPS settling)"""
    ok = (d["gps_fix"] > 0) & (np.abs(d["lat"]) > 1e-6) & np.isfinite(d["alt_baro_m"])
    idx = np.where(ok)[0]
    if len(idx) == 0:
        sys.exit("ERROR: no rows with a GPS fix.")
    t_all = (d["t_ms"] - d["t_ms"][idx[0]]) / 1000.0
    last = {}
    for i in idx:                          # the GPS updates once a second: keep the last row of each second
        last[int(np.floor(t_all[i]))] = i
    k = np.array([last[s] for s in sorted(last)], dtype=int)
    k = k[t_all[k] >= skip]
    if len(k) < 30:
        sys.exit("ERROR: only %d GPS fixes found. Need at least 30 (about 10 minutes outdoors with a fix)." % len(k))
    t = t_all[k] - t_all[k][0]
    return k, t


def enu(lat, lon):
    lat0, lon0 = np.mean(lat), np.mean(lon)
    n = np.radians(lat - lat0) * R_EARTH
    e = np.radians(lon - lon0) * R_EARTH * np.cos(np.radians(lat0))
    return e, n


def out_path(csvp, tag, ext):
    base = os.path.splitext(csvp)[0]
    return "%s_%s.%s" % (base, tag, ext)


def static(csvp, skip=0.0):
    d = load(csvp)
    k, t = gps_epochs(d, skip)
    e, n = enu(d["lat"][k], d["lon"][k])
    u = d["gps_alt_m"][k]
    u = u - np.mean(u)
    r = np.hypot(e, n)
    cep50, cep95 = np.percentile(r, 50), np.percentile(r, 95)
    drms2 = 2 * np.sqrt(np.var(e) + np.var(n))
    sats, hd = d["sats"][k], d["hdop"][k]
    # largest wander between 1-minute halves (slow drift of the GPS solution)
    m = {
        "fixes": len(k), "duration_min": t[-1] / 60.0,
        "std_east_m": np.std(e), "std_north_m": np.std(n), "std_up_m": np.std(u),
        "CEP50_m": cep50, "CEP95_m": cep95, "2DRMS_m": drms2, "max_radial_m": r.max(),
        "sats_mean": np.mean(sats), "sats_min": np.min(sats),
        "hdop_mean": np.nanmean(hd) if np.isfinite(hd).any() else float("nan"),
        "speed_mean_kmh": float(np.nanmean(d["speed_kmh"][k])) if "speed_kmh" in d else float("nan"),
    }
    txt = "\n".join("%-16s %s" % (a, ("%.3f" % b) if isinstance(b, float) else b) for a, b in m.items())
    print(txt)
    open(out_path(csvp, "gps_static_metrics", "txt"), "w").write(txt + "\n")

    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    a = ax[0, 0]
    a.scatter(e, n, s=8, c=t, cmap="viridis")
    for rad, lab in ((cep50, "CEP50 %.2f m" % cep50), (cep95, "CEP95 %.2f m" % cep95)):
        a.add_patch(plt.Circle((0, 0), rad, fill=False, ls="--", color="k", lw=1))
        a.text(0, rad, lab, ha="center", va="bottom", fontsize=8)
    a.plot(0, 0, "r+", ms=12)
    a.set_aspect("equal"); a.set_xlabel("East (m)"); a.set_ylabel("North (m)"); a.set_title("Position scatter at rest (colour = time)")
    a.grid(alpha=0.3)
    a = ax[0, 1]
    a.hist(r, bins=30, color=C["gps"], alpha=0.8)
    a.axvline(cep50, color="k", ls="--"); a.axvline(cep95, color="k", ls=":")
    a.set_xlabel("Horizontal error from mean position (m)"); a.set_ylabel("Fixes"); a.set_title("Horizontal error distribution")
    a = ax[1, 0]
    a.plot(t / 60, e, label="East", color="#1f77b4", lw=0.8); a.plot(t / 60, n, label="North", color="#e08a00", lw=0.8)
    a.plot(t / 60, u, label="Up", color="#2ca02c", lw=0.8)
    a.set_xlabel("Time (min)"); a.set_ylabel("Offset from mean (m)"); a.set_title("Position offsets over time"); a.legend(fontsize=8); a.grid(alpha=0.3)
    a = ax[1, 1]
    a.plot(t / 60, sats, color="#444", lw=1); a.set_ylabel("Satellites"); a.set_xlabel("Time (min)")
    if np.isfinite(hd).any():
        b = a.twinx(); b.plot(t / 60, hd, color=C["gps"], lw=1); b.set_ylabel("HDOP", color=C["gps"])
    a.set_title("Satellites and HDOP"); a.grid(alpha=0.3)
    fig.suptitle("M8N GPS static accuracy (%d fixes, %.1f min)" % (len(k), t[-1] / 60))
    fig.tight_layout()
    fig.savefig(out_path(csvp, "gps_static", "png"), dpi=130)
    print("wrote", out_path(csvp, "gps_static", "png"))


def fusion(csvp, skip=0.0, tau=300.0):
    d = load(csvp)
    k, t = gps_epochs(d, skip)
    gps = d["gps_alt_m"][k]
    baro = d["alt_baro_m"][k]
    n0 = max(5, int(np.searchsorted(t, 30.0)))     # zero every signal over the first 30 s, as is done before take-off
    gps = gps - np.mean(gps[:n0])
    baro = baro - np.mean(baro[:n0])
    dt = np.diff(t, prepend=t[0]); dt[0] = 1.0

    def run(tau_s):
        f = np.zeros_like(gps)
        for i in range(1, len(f)):
            K = dt[i] / (tau_s + dt[i])
            pred = f[i - 1] + (baro[i] - baro[i - 1])      # barometer gives the fast change
            f[i] = pred + K * (gps[i] - pred)              # GPS removes the slow drift
        return f

    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    slope = lambda y: float(np.polyfit(t / 60.0, y, 1)[0])
    sweep = {tt: run(tt) for tt in (30.0, 60.0, 120.0, 300.0, 600.0)}
    f = run(tau)
    m = {
        "fixes": len(k), "duration_min": t[-1] / 60.0, "skip_s": skip, "tau_s": tau,
        "baro_rms_m": rms(baro), "baro_drift_m_per_min": slope(baro),
        "baro_noise_std_m": float(np.std(np.diff(baro)) / np.sqrt(2)),
        "gps_rms_m": rms(gps), "gps_std_m": float(np.std(gps)),
        "fused_rms_m": rms(f), "fused_drift_m_per_min": slope(f),
        "fused_noise_std_m": float(np.std(np.diff(f)) / np.sqrt(2)),
    }
    for tt, ff in sweep.items():
        m["fused_rms_tau%d_m" % tt] = rms(ff)
    txt = "\n".join("%-24s %.3f" % (a_, b_) for a_, b_ in m.items())
    print(txt)
    open(out_path(csvp, "gps_fusion_metrics", "txt"), "w").write(txt + "\n")
    b_err, g_err, f_err = baro, gps, f
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
    ax[0].set_xlabel("Time (min)")
    ax[0].plot(t / 60, g_err, color=C["gps"], lw=0.8, label="GPS altitude")
    ax[0].plot(t / 60, b_err, color=C["baro"], lw=1.2, label="Barometer (zeroed at start)")
    ax[0].plot(t / 60, f_err, color=C["fused"], lw=1.6, label="Fused (baro + GPS, tau = %g s)" % tau)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("Altitude error (m)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[0].set_title("Altitude estimate of a board that did not move (true change = 0)")
    names = ["Barometer", "GPS"] + ["Fused\ntau %ds" % tt for tt in sweep]
    vals = [m["baro_rms_m"], m["gps_rms_m"]] + [rms(ff) for ff in sweep.values()]
    cols = [C["baro"], C["gps"]] + [C["fused"]] * len(sweep)
    ax[1].clear(); ax[1].bar(names, vals, color=cols)
    for i_, v_ in enumerate(vals):
        ax[1].text(i_, v_, "%.2f" % v_, ha="center", va="bottom", fontsize=8)
    ax[1].set_ylabel("RMS altitude error (m)"); ax[1].grid(alpha=0.3, axis="y")
    ax[1].set_title("RMS error of each method (true change = 0)")
    fig.tight_layout()
    fig.savefig(out_path(csvp, "gps_fusion", "png"), dpi=130)
    print("wrote", out_path(csvp, "gps_fusion", "png"))


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("static", "fusion"):
        sys.exit(__doc__)
    skip = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    (static if sys.argv[1] == "static" else fusion)(sys.argv[2], skip)
