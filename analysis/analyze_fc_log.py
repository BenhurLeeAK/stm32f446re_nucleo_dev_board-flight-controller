#!/usr/bin/env python3
"""
Turns the dashboard's CSV (Download CSV button) into report figures and numbers.
Needs:  pip install numpy matplotlib

  python analyze_fc_log.py still    fc_log.csv      board flat and still for 60 s or more
  python analyze_fc_log.py altitude fc_log.csv      lift / lower the board in steps
  python analyze_fc_log.py overview fc_log.csv      everything in one picture
  python analyze_fc_log.py tilt 0:0.3 15:14.6 30:29.4 45:44.1 60:58.9 90:88.7
        (reference:measured pairs from the dashboard's tilt table; optional third value = accel-only)

Each run writes a PNG next to the CSV and prints the numbers (also saved as *_metrics.txt).
"""
import sys, os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {"acc": "#1f77b4", "gyro": "#e08a00", "fused": "#2ca02c", "gps": "#d6336c"}


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        sys.exit("ERROR: %s has no data rows (file is empty). On the dashboard, wait until the "
                 "graphs are moving for at least 60 s, then press Download CSV again." % path)
    head, data = rows[0], rows[1:]
    if "t_ms" not in head:
        sys.exit("ERROR: %s is not a dashboard CSV (no t_ms column)." % path)
    cols = {}
    for i, h in enumerate(head):
        vals = []
        for r in data:
            try:
                vals.append(float(r[i]))
            except (ValueError, IndexError):
                vals.append(np.nan)
        cols[h] = np.array(vals)
    t = (cols["t_ms"] - cols["t_ms"][0]) / 1000.0
    return t, cols


def slope_per_min(t, y):
    ok = ~np.isnan(y)
    if ok.sum() < 5:
        return float("nan")
    return float(np.polyfit(t[ok], y[ok], 1)[0] * 60.0)


def save(fig, path, lines):
    png = os.path.splitext(path)[0] + ".png"
    fig.tight_layout()
    fig.savefig(png, dpi=160)
    txt = os.path.splitext(path)[0] + "_metrics.txt"
    open(txt, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved: {png}\nSaved: {txt}")


# ----------------------------------------------------------------------------
def mode_still(path):
    t, c = load(path)
    n0 = np.searchsorted(t, 3.0)            # ignore the first 3 s
    t, c = t[n0:], {k: v[n0:] for k, v in c.items()}
    dur = t[-1] - t[0]
    out = [f"STILL TEST  ({len(t)} samples, {dur:.0f} s, about {len(t)/dur:.1f} samples/s)"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))

    for axis, (a, g, f_, name) in enumerate([("roll_acc", "roll_gyro", "roll", "Roll"),
                                             ("pitch_acc", "pitch_gyro", "pitch", "Pitch")]):
        sa, sf = np.nanstd(c[a]), np.nanstd(c[f_])
        out.append(f"{name}: accelerometer-only noise = {sa:.3f} deg (std), fused noise = {sf:.3f} deg (std)"
                   f"  ->  fusion reduces noise {sa / max(sf, 1e-9):.1f}x")
        out.append(f"{name}: fused mean offset = {np.nanmean(c[f_]):+.2f} deg, gyro-only drift = {slope_per_min(t, c[g]):+.2f} deg/min")
        p = ax[0, axis]
        p.plot(t, c[a], color=C["acc"], lw=0.8, label="accelerometer only")
        p.plot(t, c[g], color=C["gyro"], lw=1.2, label="gyro only")
        p.plot(t, c[f_], color=C["fused"], lw=2, label="fused")
        p.set_title(f"{name} with the board still"); p.set_xlabel("time (s)"); p.set_ylabel("deg")
        p.legend(loc="best", fontsize=8); p.grid(alpha=.3)

    yd = slope_per_min(t, c["yaw"])
    out.append(f"Yaw (gyro only, no compass) drift = {yd:+.2f} deg/min")
    h = ax[1, 0]
    bins = np.linspace(np.nanmin(c["roll_acc"]) - .1, np.nanmax(c["roll_acc"]) + .1, 40)
    h.hist(c["roll_acc"], bins=bins, color=C["acc"], alpha=.6, label="accelerometer only")
    h.hist(c["roll"], bins=bins, color=C["fused"], alpha=.8, label="fused")
    h.set_title("Roll noise distribution"); h.set_xlabel("deg"); h.legend(fontsize=8); h.grid(alpha=.3)
    y = ax[1, 1]
    y.plot(t, c["yaw"], color=C["gyro"]); y.set_title(f"Yaw drift (gyro only): {yd:+.2f} deg/min")
    y.set_xlabel("time (s)"); y.set_ylabel("deg"); y.grid(alpha=.3)
    save(fig, path.replace(".csv", "_still.csv"), out)


# ----------------------------------------------------------------------------
def plateaus(t, a):
    k = 15                                   # about 1.5 s median window at 10 samples/s
    sm = np.array([np.nanmedian(a[max(0, i - k // 2): i + k // 2 + 1]) for i in range(len(a))])
    stable = np.zeros(len(a), bool)
    for i in range(10, len(a)):
        stable[i] = abs(sm[i] - sm[i - 10]) < 0.10
    runs, i = [], 0
    while i < len(a):
        if stable[i]:
            j = i
            while j + 1 < len(a) and stable[j + 1]:
                j += 1
            if j - i >= 30:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return sm, runs


def mode_altitude(path):
    t, c = load(path)
    alt = c["alt_baro_m"]
    sm, runs = plateaus(t, alt)
    out = [f"ALTITUDE TEST  ({len(t)} samples, {t[-1]:.0f} s)"]
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax[0].plot(t, alt, color=C["fused"], lw=0.8, label="barometer altitude")
    ax[0].plot(t, sm, color="k", lw=1.2, alpha=.6, label="1.5 s median")
    levels = []
    for n, (i, j) in enumerate(runs, 1):
        seg = alt[i:j + 1]
        lvl, sd = float(np.mean(seg)), float(np.std(seg)) * 100
        levels.append(lvl)
        ax[0].axvspan(t[i], t[j], color=C["acc"], alpha=.12)
        ax[0].text((t[i] + t[j]) / 2, lvl + 0.08, f"{lvl:+.2f} m", ha="center", fontsize=9)
        out.append(f"Level {n}: {t[i]:.0f}-{t[j]:.0f} s   mean {lvl:+.2f} m   noise {sd:.1f} cm (std)")
    for a, b in zip(levels, levels[1:]):
        out.append(f"Step: {b - a:+.2f} m")
    if runs:
        out.append(f"Average noise on the steady parts = {np.mean([np.std(alt[i:j+1]) for i, j in runs]) * 100:.1f} cm")
    ax[0].set_ylabel("relative altitude (m)"); ax[0].set_title("Barometer altitude"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].plot(t, c["pressure_pa"] / 100, color="#6f42c1", label="pressure (hPa)")
    ax[1].set_ylabel("hPa"); ax[1].set_xlabel("time (s)"); ax[1].grid(alpha=.3)
    ax2 = ax[1].twinx(); ax2.plot(t, c["temp_c"], color="#e08a00", label="temperature (C)"); ax2.set_ylabel("C")
    ax[1].set_title("Pressure and temperature")
    save(fig, path.replace(".csv", "_altitude.csv"), out)


# ----------------------------------------------------------------------------
def mode_overview(path):
    t, c = load(path)
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    ax[0, 0].plot(t, c["roll_acc"], color=C["acc"], lw=.7, label="accel only")
    ax[0, 0].plot(t, c["roll_gyro"], color=C["gyro"], lw=1, label="gyro only")
    ax[0, 0].plot(t, c["roll"], color=C["fused"], lw=2, label="fused"); ax[0, 0].set_title("Roll"); ax[0, 0].legend(fontsize=8)
    ax[0, 1].plot(t, c["pitch_acc"], color=C["acc"], lw=.7); ax[0, 1].plot(t, c["pitch_gyro"], color=C["gyro"], lw=1)
    ax[0, 1].plot(t, c["pitch"], color=C["fused"], lw=2); ax[0, 1].set_title("Pitch")
    ax[1, 0].plot(t, c["alt_baro_m"], color=C["fused"], label="barometer")
    if np.nansum(c["gps_fix"]) > 0:
        g = c["gps_alt_m"].copy(); g[c["gps_fix"] == 0] = np.nan
        ax[1, 0].plot(t, g - np.nanmin(g[~np.isnan(g)][:5]) if np.any(~np.isnan(g)) else g, color=C["gps"], lw=.8, label="GPS")
    ax[1, 0].set_title("Altitude (relative, m)"); ax[1, 0].legend(fontsize=8)
    fix = c["gps_fix"] == 1
    if fix.sum() > 3:
        la, lo = c["lat"][fix], c["lon"][fix]
        x = (lo - lo[0]) * 111320 * np.cos(np.radians(la[0])); y = (la - la[0]) * 110540
        ax[1, 1].plot(x, y, color=C["gps"]); ax[1, 1].plot(0, 0, "bo"); ax[1, 1].set_aspect("equal")
        ax[1, 1].set_title("GPS track (m from first fix)")
    else:
        ax[1, 1].plot(t, c["yaw"], color=C["gyro"]); ax[1, 1].set_title("Yaw (gyro only; no GPS fix in this log)")
    for a in ax.flat:
        a.grid(alpha=.3)
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_xlabel("time (s)")
    save(fig, path.replace(".csv", "_overview.csv"), [f"OVERVIEW  ({len(t)} samples, {t[-1]:.0f} s)"])


# ----------------------------------------------------------------------------
def mode_tilt(args):
    ref, fus, acc = [], [], []
    for a in args:
        p = [float(x) for x in a.split(":")]
        ref.append(p[0]); fus.append(p[1]); acc.append(p[2] if len(p) > 2 else np.nan)
    ref, fus, acc = map(np.array, (ref, fus, acc))
    out = ["TILT ACCURACY", "reference   fused   error" + ("   accel-only   error" if not np.all(np.isnan(acc)) else "")]
    for r, f_, a in zip(ref, fus, acc):
        out.append(f"{r:9.1f}  {f_:7.1f}  {f_ - r:+6.2f}" + (f"   {a:9.1f}  {a - r:+6.2f}" if not np.isnan(a) else ""))
    mae = np.mean(np.abs(fus - ref))
    out.append(f"Mean absolute error (fused) = {mae:.2f} deg, worst = {np.max(np.abs(fus - ref)):.2f} deg")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    ax[0].plot([ref.min(), ref.max()], [ref.min(), ref.max()], "k--", lw=1, label="ideal")
    ax[0].plot(ref, fus, "o-", color=C["fused"], label="fused")
    if not np.all(np.isnan(acc)):
        ax[0].plot(ref, acc, "s", color=C["acc"], label="accelerometer only")
    ax[0].set_xlabel("reference angle (deg)"); ax[0].set_ylabel("measured (deg)"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[0].set_title("Measured vs true angle")
    ax[1].bar(range(len(ref)), fus - ref, color=C["fused"]); ax[1].set_xticks(range(len(ref))); ax[1].set_xticklabels([f"{r:g}" for r in ref])
    ax[1].axhline(0, color="k", lw=.8); ax[1].set_xlabel("reference angle (deg)"); ax[1].set_ylabel("error (deg)")
    ax[1].set_title(f"Error per angle (mean abs {mae:.2f} deg)"); ax[1].grid(alpha=.3)
    save(fig, "tilt_accuracy.csv", out)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    m = sys.argv[1]
    if m == "tilt":
        mode_tilt(sys.argv[2:])
    elif m == "still":
        mode_still(sys.argv[2])
    elif m == "altitude":
        mode_altitude(sys.argv[2])
    elif m == "overview":
        mode_overview(sys.argv[2])
    else:
        print(__doc__)
