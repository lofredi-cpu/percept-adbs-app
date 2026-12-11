"""Abbildungen (.png, .svg, Plotdaten .mat für optionales .fig) und 1-Seiten-PDF."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, LogLocator
from scipy.io import savemat
from .i18n import T, fmt, cond_label, art_lines, date
from . import __version__

INK, QUIET, RED, DARKRED = "#2E2E2E", "#7A7A7A", "#B0413E", "#7A1F2B"
COND = {"MedOffStimOff": ("#3A3A3A", "-"), "MedOffStimOn": ("#2B5C8A", "--"), "MedOnStimOff": ("#2A9D9B", "-"), "MedOnStimOn": (RED, "--")}
MOVE = (DARKRED, "-.")
RAMP = LinearSegmentedColormap.from_list("hug", ["#14263F", "#2B5C8A", "#2A9D9B", "#9FD6D4"])
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Inter", "DejaVu Sans"], "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6E6E6E", "axes.labelcolor": "#3A3A3A", "xtick.color": "#3A3A3A", "ytick.color": "#3A3A3A", "axes.linewidth": 0.6})


def _tidy(ax):
    ax.yaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))


def _sm(p):
    return np.exp(np.convolve(np.log(np.maximum(p, 1e-12)), np.ones(3) / 3, "same"))


def _arr(sp):
    return np.array(sp["f"]), np.array(sp["p"])


def _save(fig, folder, name, plotdata):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(folder / f"{name}.{ext}", dpi=200 if ext == "png" else None)
    savemat(folder / f"{name}_plotdata.mat", {"plotdata": plotdata}, long_field_names=True)
    plt.close(fig)


def cond_panel(ax, e, peak_f, lang, title, ylab=False):
    t = T[lang]; ax.axvspan(13, 35, color="#EEF2F5", zorder=0)
    data = {}
    for cond, (col, ls) in COND.items():
        sp = e["cond"].get(cond)
        if not sp:
            continue
        f, p = _arr(sp); m = (f >= 5) & (f <= 40)
        ax.semilogy(f[m], _sm(p)[m], color=col, ls=ls, lw=1.3)
        data[cond] = {"f": f[m], "p": p[m]}
        if sp["src"].startswith("Ramp"):
            ax.text(0.03, 0.03, f"Stim ON = {fmt(float(sp['src'].split()[1]), lang)} mA (Ramping)", transform=ax.transAxes, fontsize=6, color=col)
    for cond, sp in e["move"].items():
        f, p = _arr(sp); m = (f >= 5) & (f <= 40)
        ax.semilogy(f[m], _sm(p)[m], color=MOVE[0], ls=MOVE[1], lw=1.2)
    if e.get("med"):
        ax.axvline(e["med"]["f"], color=COND["MedOnStimOff"][0], lw=0.9, ls=":")
        ax.text(e["med"]["f"], 1.0, f" {fmt(e['med']['f'], lang)} Hz", color=COND["MedOnStimOff"][0], fontsize=6.5, va="top", transform=ax.get_xaxis_transform())
    base = e["cond"].get("MedOffStimOff")
    if base and peak_f:
        f, p = _arr(base); i = np.argmin(abs(f - peak_f)); y = _sm(p)[i]
        ax.plot(peak_f, y, "o", ms=4, color="#3A3A3A", zorder=5)
        ax.annotate(f"{fmt(peak_f, lang)} Hz", (peak_f, y), xytext=(4, 4), textcoords="offset points", fontsize=6.5, color=INK)
    _tidy(ax); ax.set_xlim(5, 40); ax.set_xlabel(t["hz"], fontsize=6.5)
    if ylab:
        ax.set_ylabel(t["pw"], fontsize=6.5)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK, pad=4)
    return data


def ramp_panel(ax, rp, resp_f, lang, title, fmin=8, fmax=35):
    t = T[lang]; amps = rp["amps"]; mx = max(amps) if amps else 1; data = {"amps": np.array(amps, float)}
    for a in amps:
        f, p = _arr(rp["spectra"][str(a)]); m = (f >= fmin) & (f <= fmax)
        ax.semilogy(f[m], _sm(p)[m], color=RAMP(a / max(mx, 0.5)), lw=1.1)
        data[f"mA_{str(a).replace('.', '_')}"] = p[m]; data["f"] = f[m]
    if resp_f:
        ax.axvline(resp_f, color=RED, lw=0.9, ls=":")
        ax.text(resp_f, 1.0, f" {fmt(resp_f, lang)} Hz", color=RED, fontsize=6.5, va="top", transform=ax.get_xaxis_transform())
    _tidy(ax); ax.set_xlim(fmin, fmax); ax.set_xlabel(t["hz"], fontsize=6.5)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK, pad=4)
    return data


def gamma_panel(ax, rp, g, lang):
    for a in sorted(rp["amps"], key=lambda a: a >= g["ma"]):
        f, p = _arr(rp["spectra"][str(a)]); m = (f >= 50) & (f <= 80); hit = a >= g["ma"]
        ax.semilogy(f[m], p[m], color=RED if hit else RAMP(a / max(rp["amps"])), lw=1.2 if hit else 0.6, alpha=1 if hit else 0.7)
    ax.set_xlim(50, 80); ax.tick_params(labelsize=5.5, length=2); ax.set_yticks([]); ax.minorticks_off(); ax.spines["left"].set_visible(False)
    ax.set_title(f"{g['ch']} · {fmt(g['ma'], lang)} mA · 50–80 Hz", fontsize=6.5, color=INK, loc="left", pad=2)


def _ramp_of(e):
    return e["ramp"].get("RampMedOff") or e["ramp"].get("RampMedOn")


def figures(res, out_dir, lang="de"):
    """Einzelabbildungen je Kanal und Konditionsübersicht."""
    out = Path(out_dir) / "figures"; stem = f"{res['sub']}_ses-{res['ses']}"; t = T[lang]
    for h, H in res["hemis"].items():
        hl = t["left"] if h == "L" else t["right"]
        for c, e in H["channels"].items():
            for k, rp in e["ramp"].items():
                if not rp["amps"]:
                    continue
                fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
                rf = (e.get("dbs") or {}).get("f")
                d1 = ramp_panel(ax[0], rp, None, lang, f"{hl} {c} · 1–100 Hz", 1, 100)
                d2 = ramp_panel(ax[1], rp, rf, lang, f"{hl} {c} · 8–35 Hz")
                ax[0].set_ylabel(t["pw"], fontsize=6.5)
                sm = plt.cm.ScalarMappable(cmap=RAMP, norm=plt.Normalize(0, max(rp["amps"]))); fig.colorbar(sm, ax=ax, label="mA", shrink=0.8)
                _save(fig, out, f"{stem}_desc-{k}{h}{c.replace('-', '')}_spectra", {"full": d1, "beta": d2})
        chs = list(H["channels"])
        fig, axs = plt.subplots(1, len(chs), figsize=(3 * len(chs), 3), squeeze=False)
        pd = {}
        for ax, c in zip(axs[0], chs):
            pk = (H["channels"][c].get("peak") or {}).get("f")
            pd[f"ch_{c.replace('-', '_')}"] = cond_panel(ax, H["channels"][c], pk, lang, f"{hl} {c}", ax is axs[0][0])
        _save(fig, out, f"{stem}_desc-Conditions{h}_spectra", pd)
        g = H.get("gamma")
        if g:
            rp = _ramp_of(H["channels"][g["ch"]])
            if rp and str(g["ma"]) in rp["spectra"]:
                fig, ax = plt.subplots(figsize=(4, 2.6)); gamma_panel(ax, rp, g, lang)
                _save(fig, out, f"{stem}_desc-Gamma{h}_spectra", {"ma": g["ma"], "f": g["f"]})


def pdf(res, path, lang, name):
    t = T[lang]
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.955, name, fontsize=13, fontweight="bold", color=INK)
    wk = f" ({res['weeks']} {t['weeks']} {t['post']})" if res.get("weeks") is not None else ""
    fig.text(0.04, 0.927, f"{res['sub']} · ses-{res['ses']}{wk} · {date(res['date'], lang)}", fontsize=8.5, color=QUIET)
    fig.text(0.96, 0.955, t["title"], fontsize=10, color=INK, ha="right")
    allc = ["MedOffStimOff", "MedOffStimOn", "MedOnStimOff", "MedOnStimOn", "RampMedOff", "Move"]
    have = [cond_label(c, lang) for c in allc if c in res["available"]]
    miss = [cond_label(c, lang) for c in allc if c not in res["available"] and c != "RampMedOn"]
    fig.text(0.96, 0.927, f"{t['have']}: {', '.join(have)}" + (f"   ·   {t['miss']}: {', '.join(miss)}" if miss else ""), fontsize=8, color=RED if miss else QUIET, ha="right")
    hem = [h for h in ("L", "R") if h in res["hemis"]]
    gs = fig.add_gridspec(max(len(hem), 1), 5, left=0.055, right=0.985, top=0.85, bottom=0.2, wspace=0.32, hspace=0.42, width_ratios=[1, 1, 1, 1, 1.15])
    foot = []
    for r, h in enumerate(hem):
        H = res["hemis"][h]; hl = t["left"] if h == "L" else t["right"]
        chs = [c for c in ("0-2", "1-3") if c in H["channels"] and _ramp_of(H["channels"][c])] or \
              [c for c in H["channels"] if _ramp_of(H["channels"][c]) or H["channels"][c]["cond"]][:2]
        for i, c in enumerate(chs[:2]):
            e = H["channels"][c]
            pk = (e.get("peak") or {}).get("f")
            cond_panel(fig.add_subplot(gs[r, i]), e, pk, lang, f"{hl} {c} · {t['cond']}", i == 0)
            rp = _ramp_of(e); ax2 = fig.add_subplot(gs[r, i + 2])
            if rp and rp["amps"]:
                rf = (e.get("dbs") or {}).get("f")
                ramp_panel(ax2, rp, rf, lang, f"{hl} {c} · {t['ramp']} 0–{fmt(max(rp['amps']), lang)} mA")
                lvl = rp.get("level") or ""
                foot.append(f"{hl} {c}: {t['level']} {lvl}, {rp['stim_hz']} Hz")
            else:
                ax2.axis("off"); ax2.text(0.5, 0.5, f"{t['ramp']}: {t['missing']}", ha="center", color=QUIET, transform=ax2.transAxes)
        sg = gs[r, 4].subgridspec(2, 1, height_ratios=[2.3, 1], hspace=0.45); ax = fig.add_subplot(sg[0]); ax.axis("off")
        bp, dr, mr, g, th = H.get("beta_peak"), H.get("dbs_resp"), H.get("med_resp"), H.get("gamma"), H.get("thresholds")
        val = lambda d, k="f": f"{d['ch']} · {fmt(d[k], lang)} Hz" + (f" ({fmt(d['db'], lang)} dB)" if "db" in d else "") if d else "–"
        rows = [(t["peak"], val(bp)), (t["dbs"], val(dr)), (t["med"], val(mr)),
                (t["bmax"], f"{fmt(H['beta_max']['v'], lang, 2)} · {cond_label(H['beta_max']['cond'], lang, True)}" if H.get("beta_max") else "–"),
                (t["bmin"], f"{fmt(H['beta_min']['v'], lang, 2)} · {cond_label(H['beta_min']['cond'], lang, True)}" if H.get("beta_min") else "–"),
                (t["thr"], f"{fmt(th['lower'], lang, 2)} – {fmt(th['upper'], lang, 2)}" if th else "–")]
        ax.text(0, 1.02, hl, fontsize=8.5, color=INK, fontweight="bold", transform=ax.transAxes, va="bottom")
        y = 0.93
        for a, b in rows:
            ax.text(0, y, a, fontsize=7, color=QUIET, transform=ax.transAxes); ax.text(0.42, y, b, fontsize=7, color=INK, transform=ax.transAxes); y -= 0.13
        y -= 0.03
        gtxt = f"{g['ch']} · {t['at']} {fmt(g['ma'], lang)} mA ({fmt(g['f'], lang)} Hz)" if g else t["none"]
        arts = art_lines(H.get("artifacts", []), lang)
        if th and th.get("cave"):
            arts.append(t["move_low"])
        ax.text(0, y, "CAVE " + t["gam"], fontsize=7, color=QUIET, transform=ax.transAxes); ax.text(0.42, y, gtxt, fontsize=7, color=RED if g else INK, transform=ax.transAxes); y -= 0.13
        ax.text(0, y, "CAVE " + t["art"], fontsize=7, color=QUIET, transform=ax.transAxes)
        for line in (arts or [t["none"]])[:3]:
            ax.text(0.42, y, line, fontsize=7, color=RED if arts else INK, transform=ax.transAxes); y -= 0.1
        if g:
            rp = _ramp_of(H["channels"][g["ch"]])
            if rp and str(g["ma"]) in rp["spectra"]:
                gamma_panel(fig.add_subplot(sg[1]), rp, g, lang)
    hs = [Line2D([], [], color=c, ls=s, lw=1.3) for c, s in COND.values()] + [Line2D([], [], color=MOVE[0], ls=MOVE[1], lw=1.3)]
    fig.legend(hs, [cond_label(c, lang) for c in COND] + [t["move"]], loc="lower left", bbox_to_anchor=(0.035, 0.095), ncol=5, frameon=False, fontsize=6.8, handlelength=2.6)
    fig.legend([Line2D([], [], color="#3A3A3A", marker="o", ls="", ms=4), Line2D([], [], color=RED, ls=":", lw=1), Line2D([], [], color=COND["MedOnStimOff"][0], ls=":", lw=1)], [t["peak"], t["dbs"], t["med"]],
               loc="lower left", bbox_to_anchor=(0.035, 0.07), ncol=3, frameon=False, fontsize=6.8)
    mx = max([max(_ramp_of(e)["amps"]) for H in res["hemis"].values() for e in H["channels"].values() if _ramp_of(e) and _ramp_of(e)["amps"]] or [4])
    cax = fig.add_axes([0.80, 0.125, 0.17, 0.008]); fig.text(0.80, 0.145, f"{t['ramp']} (mA)", fontsize=6.5, color=INK)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=RAMP, norm=plt.Normalize(0, mx)), cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5.5, length=2); cb.outline.set_visible(False)
    stim = "; ".join(f"{s['hemi']} {s['group']}{'*' if s['active'] else ''}: {s['amp_ma']} mA, {s['rate_hz']} Hz, {s['pw_us']} µs, {'/'.join(x.split('_')[-1] for x in s['contacts'])}" for s in res.get("stim", []))
    meta = res.get("meta", {})
    mtxt = "; ".join(f"{cond_label(c, lang)}: " + ", ".join(f"{t.get(k, k)} {v}" for k, v in m.items()) for c, m in meta.items() if isinstance(m, dict) and m)
    fig.text(0.04, 0.06, "  ·  ".join(foot), fontsize=5.6, color=QUIET)
    fig.text(0.04, 0.045, (f"{t['stim']}: {stim}" + (f"   ·   {mtxt}" if mtxt else ""))[:260], fontsize=5.6, color=QUIET)
    fig.text(0.04, 0.03, t["bunit"] + " " + t["meth"] + f" percept-app v{__version__} · {res['created'][:10]}", fontsize=5.6, color=QUIET)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path); plt.close(fig)
