"""Auswertung aller Aufnahmen eines Zeitpunkts (sub/ses) -> results.json."""
import json, datetime as dt
from pathlib import Path
import numpy as np
from . import analysis as A
from .analysis import COND_ORDER

FMAX = 100


def _load_cache(folder):
    recs = []
    for p in sorted(folder.glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        recs.append({"base": p.stem, "data": z["data"], "fs": float(z["fs"]), "names": [str(n) for n in z["names"]],
                     "ma": z["ma"] if z["ma"].size else None, "kind": str(z["kind"]), "cond": str(z["cond"]),
                     "task": str(z["task"]), "movement": bool(z["movement"]), "meta": json.loads(str(z["meta"])),
                     "lfp": json.loads(str(z["lfp"])), "clin": json.loads(str(z["clin"]))})
    return recs


def _spec(segs, fs, nper=None):
    f, p = A.psd(segs, fs, nper)
    if f is None:
        return None
    m = f <= FMAX
    return {"f": f[m].round(2).tolist(), "p": p[m].tolist(), "dur": round(sum(len(s) for s in segs) / fs, 1)}


def _clean(x, fs, sel=None):
    x = A.highpass(x, fs)
    m, bad = A.clean_windows(x, fs)
    if sel is not None:
        m &= sel
    return A.segments(x, m, int(fs)), bad


def analyze(root, sub, ses, overrides=None):
    root = Path(root)
    out_dir = root / "derivatives" / "percept-report" / sub / f"ses-{ses}"
    dev = json.loads((out_dir / "cache" / "device.json").read_text(encoding="utf-8"))
    recs = _load_cache(out_dir / "cache")
    res_path = out_dir / f"{sub}_ses-{ses}_results.json"
    old = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    ov = dict(old.get("overrides", {})); ov.update(overrides or {})
    hemis = {}
    notes = []

    def ch_entry(h, c):
        return hemis.setdefault(h, {"channels": {}, "artifacts": []})["channels"].setdefault(c, {"cond": {}, "survey": {}, "ramp": {}, "move": {}})

    for r in recs:
        fs = r["fs"]
        for i, name in enumerate(r["names"]):
            h, c = name.split("_", 1); x = r["data"][i]; e = ch_entry(h, c)
            stat = dev["status"].get(f"{h} {c}")
            if stat and stat != "ARTIFACT_NOT_PRESENT" and f"{c}: {stat}" not in hemis[h]["artifacts"]:
                hemis[h]["artifacts"].append(f"{c}: {stat}")
            if A.ecg_check(A.highpass(x, fs), fs) and f"{c}: ECG" not in hemis[h]["artifacts"]:
                hemis[h]["artifacts"].append(f"{c}: ECG")
            cond = r["cond"]
            if cond.startswith("Ramp"):
                pl = A.plateaus(r["ma"], fs)
                xs = A.highpass(x, fs)
                amps = sorted(pl)
                rp = {"amps": amps, "spectra": {}, "gamma_db": {}, "stim_hz": r["meta"].get("rate_hz") or 125,
                      "sense_hz": r["meta"].get("sense_hz"), "level": r["meta"].get("level"), "clin": r["clin"], "lfp": {}}
                for a in amps:
                    segs = [xs[s:b] for s, b in pl[a] if b - s > fs]
                    sp = _spec(segs, fs)
                    if sp:
                        rp["spectra"][str(a)] = sp
                        f2, p2 = A.psd(segs, fs, int(2 * fs))
                        rp["gamma_db"][str(a)] = A.gamma_db(f2, p2, rp["stim_hz"])
                if r["lfp"]:
                    lt = np.array(r["lfp"]["t"]); lv = np.array(r["lfp"]["lfp"]); lm = np.array(r["lfp"]["ma"])
                    for a in amps:
                        sel = np.isclose(lm, a)
                        if sel.any():
                            rp["lfp"][str(a)] = float(np.median(lv[sel]))
                rp["amps"] = [a for a in amps if str(a) in rp["spectra"]]
                hi = max(amps) if amps else None
                if hi is not None:  # Stim-Artefakt: Breitband 90-120 Hz bei max. Amplitude
                    f0 = np.array(rp["spectra"][str(min(amps))]["f"]); p0 = np.array(rp["spectra"][str(min(amps))]["p"]); p1 = np.array(rp["spectra"][str(hi)]["p"])
                    b = (f0 >= 90) & (f0 <= 120)
                    if 10 * np.log10(p1[b].mean() / p0[b].mean()) > 6:
                        hemis[h]["artifacts"].append(f"{c}: Stim {hi} mA")
                e["ramp"][cond] = rp
                continue
            # Ruhe-/Task-Aufnahmen
            sel = None
            if r["ma"] is not None:
                target = 0 if cond.endswith("StimOff") else float(np.max(r["ma"]))
                sel = np.isclose(r["ma"], target)
            segs, bad = _clean(x, fs, sel)
            if bad > 5:
                hemis[h]["artifacts"].append(f"{c}: {'Move' if r['movement'] else 'Artefakt'} {bad:.0f} %")
            sp = _spec(segs, fs)
            if not sp:
                continue
            sp["src"] = r["kind"]
            if r["movement"]:
                prev = e["move"].get(cond)
                if not prev or sp["dur"] > prev["dur"]:
                    e["move"][cond] = sp
            elif r["kind"] == "Survey":
                prev = e["survey"].get(cond)
                if prev:  # mehrere Surveys: gewichtet mitteln
                    w1, w2 = prev["dur"], sp["dur"]
                    sp["p"] = ((np.array(prev["p"]) * w1 + np.array(sp["p"]) * w2) / (w1 + w2)).tolist(); sp["dur"] = w1 + w2
                e["survey"][cond] = sp
            else:
                prev = e["cond"].get(cond)
                if not prev or (sp["src"] == "Indefinite" and prev["src"] != "Indefinite") or (sp["src"] == prev["src"] and sp["dur"] > prev["dur"]):
                    e["cond"][cond] = sp
    # Quellenwahl: Indefinite > Streaming (falls länger als Survey) > Survey; Ramping als Ersatz
    for h, H in hemis.items():
        for c, e in H["channels"].items():
            for cond in COND_ORDER:
                cur, sv = e["cond"].get(cond), e["survey"].get(cond)
                if sv and (not cur or (cur["src"] != "Indefinite" and cur["dur"] <= sv["dur"])):
                    e["cond"][cond] = dict(sv)
            for med in ("MedOff", "MedOn"):
                rp = e["ramp"].get("Ramp" + med)
                if not rp or not rp["amps"]:
                    continue
                if f"{med}StimOn" not in e["cond"]:
                    a = max(rp["amps"]); e["cond"][f"{med}StimOn"] = dict(rp["spectra"][str(a)], src=f"Ramping {a} mA")
                if f"{med}StimOff" not in e["cond"] and 0.0 in rp["amps"]:
                    e["cond"][f"{med}StimOff"] = dict(rp["spectra"]["0.0"], src="Ramping 0 mA")
    # Detektionen je Hemisphäre
    for h, H in hemis.items():
        chs = H["channels"]
        cand = {c: e["survey"].get("MedOffStimOff") or e["cond"].get("MedOffStimOff") for c, e in chs.items()}
        cand = {c: v for c, v in cand.items() if v}
        if cand:
            pk = {c: A.periodic_peak(np.array(v["f"]), np.array(v["p"])) for c, v in cand.items()}
            c = max(pk, key=lambda k: pk[k][1]); H["beta_peak"] = {"ch": c, "f": pk[c][0]}
            for cc, (ff, _) in pk.items():
                chs[cc]["peak_f"] = ff
        best = None
        for c, e in chs.items():
            rp = e["ramp"].get("RampMedOff") or e["ramp"].get("RampMedOn")
            if rp and len(rp["amps"]) >= 2:
                lo = min(rp["amps"]); eff = rp["clin"].get("clin_eff")
                hi = min(rp["amps"], key=lambda a: abs(a - float(eff))) if eff not in (None, "") else max(rp["amps"])
                if hi == lo:
                    hi = max(rp["amps"])
                f = np.array(rp["spectra"][str(lo)]["f"])
                fr, db = A.resp_freq(f, np.array(rp["spectra"][str(lo)]["p"]), np.array(rp["spectra"][str(hi)]["p"]))
                e["dbs"] = {"f": fr, "db": round(db, 1)}
                if best is None or db < best["db"]:
                    best = {"ch": c, "f": fr, "db": round(db, 1), "from": lo, "to": hi}
            elif "MedOffStimOff" in e["cond"] and "MedOffStimOn" in e["cond"] and not e["cond"]["MedOffStimOn"]["src"].startswith("Ramp"):
                a, b = e["cond"]["MedOffStimOff"], e["cond"]["MedOffStimOn"]
                fr, db = A.resp_freq(np.array(a["f"]), np.array(a["p"]), np.array(b["p"]))
                if best is None or db < best["db"]:
                    best = {"ch": c, "f": fr, "db": round(db, 1)}
        H["dbs_resp"] = best
        med = None
        for c, e in chs.items():
            for st in ("StimOff", "StimOn"):
                a, b = e["cond"].get("MedOff" + st), e["cond"].get("MedOn" + st)
                if a and b:
                    fr, db = A.resp_freq(np.array(a["f"]), np.array(a["p"]), np.array(b["p"]))
                    if med is None or db < med["db"]:
                        med = {"ch": c, "f": fr, "db": round(db, 1), "stim": st}
                    break
        H["med_resp"] = med
        g = None
        for c, e in chs.items():
            for k, rp in e["ramp"].items():
                hits = [a for a in rp["amps"] if rp["gamma_db"].get(str(a), 0) >= 6]
                if hits:
                    first = min(hits)
                    if g is None or first < g["ma"]:
                        g = {"ch": c, "ma": first, "f": rp["stim_hz"] / 2, "db": round(rp["gamma_db"][str(max(hits))], 1), "cond": k}
        H["gamma"] = g
    # manuelle Korrekturen
    for key, val in ov.items():
        h, what = key.split(".", 1)
        if h not in hemis or val in (None, ""):
            continue
        H = hemis[h]; val = float(val)
        tgt = {"beta_peak_f": "beta_peak", "dbs_resp_f": "dbs_resp", "med_resp_f": "med_resp"}.get(what)
        if tgt:
            H[tgt] = dict(H.get(tgt) or {"ch": next(iter(H["channels"]))}, f=val, manual=True)
        elif what == "gamma_ma":
            H["gamma"] = dict(H.get("gamma") or {"ch": next(iter(H["channels"])), "f": 62.5}, ma=val, manual=True) if val > 0 else None
    # Beta-Amplituden und Schwellen bei DBS-responsiver Frequenz
    for h, H in hemis.items():
        ref = H.get("dbs_resp") or H.get("beta_peak")
        if not ref:
            continue
        e = H["channels"][ref["ch"]]; fc = ref["f"]; vals = {}
        for cond, sp in e["cond"].items():
            vals[cond] = A.band_power(np.array(sp["f"]), np.array(sp["p"]), fc)
        for cond, sp in e["move"].items():
            vals["Move" + cond] = A.band_power(np.array(sp["f"]), np.array(sp["p"]), fc)
        H["beta"] = {k: round(v, 3) for k, v in vals.items()}
        if vals:
            kmax = max(vals, key=vals.get); kmin = min(vals, key=vals.get)
            H["beta_max"] = {"cond": kmax, "v": round(vals[kmax], 3)}; H["beta_min"] = {"cond": kmin, "v": round(vals[kmin], 3)}
        up, lo = vals.get("MedOffStimOff"), vals.get("MedOnStimOn")
        mv = [v for k, v in vals.items() if k.startswith("Move")]
        if up and lo and mv and not e["cond"]["MedOnStimOn"]["src"].startswith("Ramp"):
            thr = {"upper": round(float(ov.get(f"{h}.upper", up * 0.9)), 3), "lower": round(float(ov.get(f"{h}.lower", lo * 1.1)), 3)}
            if min(mv) < thr["lower"]:
                thr["cave"] = "move_below_lower"
            H["thresholds"] = thr
        else:
            H["thresholds"] = None
    conds_avail = sorted({k for H in hemis.values() for e in H["channels"].values() for k, v in e["cond"].items() if not v["src"].startswith("Ramp")}
                         | {k for H in hemis.values() for e in H["channels"].values() for k in e["ramp"]}
                         | {"Move" for H in hemis.values() for e in H["channels"].values() if e["move"]})
    impl = dev.get("implant", ""); sess = dev.get("session", "")
    try:
        weeks = (dt.datetime.fromisoformat(sess.replace("Z", "+00:00")) - dt.datetime.fromisoformat(impl.replace("Z", "+00:00"))).days // 7
    except Exception:
        weeks = None
    res = {"sub": sub, "ses": ses, "date": sess[:10], "implant": impl[:10], "weeks": weeks, "available": conds_avail,
           "hemis": hemis, "stim": dev.get("stim", []), "meta": dev.get("meta", {}), "overrides": ov,
           "created": dt.datetime.now().isoformat(timespec="seconds")}
    res_path.write_text(json.dumps(res), encoding="utf-8")
    return res
