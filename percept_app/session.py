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
                     "lfp": json.loads(str(z["lfp"])), "clin": json.loads(str(z["clin"])),
                     "condmeta": json.loads(str(z["condmeta"])) if "condmeta" in z.files else {}})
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
    ov = {k: v for k, v in ov.items() if v is not None and "." not in k or (v is not None and k.split(".", 1)[1] in ("gamma_ma", "lower", "upper"))}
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
    # Detektionen je Kanal (nur echte Peaks über dem 1/f-Anteil), dann bestes Kanal je Hemisphäre
    def arr(sp):
        return np.array(sp["f"]), np.array(sp["p"])

    def pick(f, pref, peff, fx=None):
        """Peak der Referenz mit stärkster Abnahme; fx = manuell gesetzte Frequenz."""
        if fx is not None:
            return {"f": fx, "db": round(A.db_at(f, pref, peff, fx), 1), "manual": True}
        cands = A.periodic_peaks(f, pref, *A.SEARCH)
        if not cands:
            return None
        best = min(cands, key=lambda c: A.db_at(f, pref, peff, c[0]))
        db = A.db_at(f, pref, peff, best[0])
        return {"f": best[0], "db": round(db, 1)} if db <= -3 else None

    for h, H in hemis.items():
        for c, e in H["channels"].items():
            o = {k: ov.get(f"{h}|{c}|{k}") for k in ("peak", "dbs", "med")}
            o = {k: (None if v in (None, "") else float(v)) for k, v in o.items()}
            disc = {k for k, v in o.items() if v == 0}
            base = e["survey"].get("MedOffStimOff") or e["cond"].get("MedOffStimOff")
            e["peak"] = e["dbs"] = e["med"] = None
            if base and "peak" not in disc:
                f, p = arr(base)
                if o["peak"]:
                    e["peak"] = {"f": o["peak"], "res": A.residual_at(f, p, o["peak"]), "manual": True}
                else:
                    pk = A.periodic_peaks(f, p, *A.BETA)
                    if pk:
                        bf, br = max(pk, key=lambda x: x[1]); e["peak"] = {"f": bf, "res": br}
            rp = e["ramp"].get("RampMedOff") or e["ramp"].get("RampMedOn")
            if "dbs" not in disc:
                if rp and len(rp["amps"]) >= 2:
                    lo = min(rp["amps"]); eff = rp["clin"].get("clin_eff")
                    hi = min(rp["amps"], key=lambda a: abs(a - float(eff))) if eff not in (None, "") else max(rp["amps"])
                    hi = max(rp["amps"]) if hi == lo else hi
                    f, p0 = arr(rp["spectra"][str(lo)]); _, p1 = arr(rp["spectra"][str(hi)])
                    e["dbs"] = pick(f, p0, p1, o["dbs"] or None)
                    if e["dbs"]:
                        e["dbs"].update({"from": lo, "to": hi})
                elif "MedOffStimOff" in e["cond"] and "MedOffStimOn" in e["cond"]:
                    f, p0 = arr(e["cond"]["MedOffStimOff"]); _, p1 = arr(e["cond"]["MedOffStimOn"])
                    e["dbs"] = pick(f, p0, p1, o["dbs"] or None)
            if "med" not in disc:
                for st in ("StimOff", "StimOn"):
                    a_, b_ = e["cond"].get("MedOff" + st), e["cond"].get("MedOn" + st)
                    if a_ and b_ and not (a_["src"].startswith("Ramp") or b_["src"].startswith("Ramp")):
                        f, p0 = arr(a_); _, p1 = arr(b_)
                        e["med"] = pick(f, p0, p1, o["med"] or None)
                        if e["med"]:
                            e["med"]["stim"] = st
                        break
        def best(key, score):
            items = [(c, e[key]) for c, e in H["channels"].items() if e.get(key)]
            if not items:
                return None
            c, v = (max if score == "max" else min)(items, key=lambda x: x[1]["res" if key == "peak" else "db"])
            return dict(v, ch=c)
        H["beta_peak"] = best("peak", "max"); H["dbs_resp"] = best("dbs", "min"); H["med_resp"] = best("med", "min")
        g = None
        for c, e in H["channels"].items():
            for k, rp in e["ramp"].items():
                hits = [a for a in rp["amps"] if rp["gamma_db"].get(str(a), 0) >= 6]
                if hits:
                    first = min(hits)
                    if g is None or first < g["ma"]:
                        g = {"ch": c, "ma": first, "f": rp["stim_hz"] / 2, "db": round(rp["gamma_db"][str(max(hits))], 1), "cond": k}
        gm = ov.get(f"{h}.gamma_ma")
        if gm not in (None, ""):
            g = dict(g or {"ch": next(iter(H["channels"])), "f": 62.5}, ma=float(gm), manual=True) if float(gm) > 0 else None
        H["gamma"] = g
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
           "hemis": hemis, "stim": dev.get("stim", []),
           "meta": {r["cond"]: {k: v for k, v in r["condmeta"].items() if v not in (None, "") and k not in ("examiner", "note")} for r in recs if any(v not in (None, "") for k, v in r["condmeta"].items() if k not in ("examiner", "note"))}, "overrides": ov,
           "created": dt.datetime.now().isoformat(timespec="seconds")}
    res_path.write_text(json.dumps(res), encoding="utf-8")
    return res
