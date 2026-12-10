"""Percept-JSON einlesen: Aufnahmen, Geräteinfo, Pseudonymisierung."""
import copy, json, datetime as dt
import numpy as np

FS_DEFAULT = 250
NAME_FIELDS = ["PatientFirstName", "PatientLastName", "PatientDateOfBirth", "PatientId", "ClinicianNotes"]
DEVICE_FIELDS = ["NeurostimulatorSerialNumber", "DeviceName"]


def chname(c):
    """'SensingChannelDef.ZERO_TWO_LEFT' -> ('L', '0-2'); segmentierte Kanäle bleiben lesbar."""
    c = c.split(".")[-1]
    h = "L" if "LEFT" in c else "R"
    core = c.replace("_LEFT", "").replace("_RIGHT", "")
    for a, b in [("ZERO", "0"), ("ONE", "1"), ("TWO", "2"), ("THREE", "3")]:
        core = core.replace(a, b)
    return h, core.replace("_AND_", "-").replace("_", "-")


def parse_time(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def patient_info(d):
    p = (d.get("PatientInformation") or {}).get("Final") or (d.get("PatientInformation") or {}).get("Initial") or {}
    dev = (d.get("DeviceInformation") or {}).get("Final") or {}
    return {
        "first": p.get("PatientFirstName", ""), "last": p.get("PatientLastName", ""),
        "dob": p.get("PatientDateOfBirth", ""), "pid": p.get("PatientId", ""),
        "gender": p.get("PatientGender", "").split(".")[-1], "diagnosis": p.get("Diagnosis", "").split(".")[-1],
        "serial": dev.get("NeurostimulatorSerialNumber", ""), "implant": dev.get("ImplantDate", ""),
        "session": d.get("SessionDate", ""),
    }


def sanitize(d):
    d = copy.deepcopy(d)
    for k in ("Initial", "Final"):
        p = (d.get("PatientInformation") or {}).get(k)
        if p:
            for f in NAME_FIELDS:
                if f in p:
                    p[f] = ""
        dv = (d.get("DeviceInformation") or {}).get(k)
        if dv:
            for f in DEVICE_FIELDS:
                if f in dv:
                    dv[f] = ""
    return d


def suggest_ses(implant, session, points=(1, 3, 6, 12, 24)):
    try:
        months = (parse_time(session) - parse_time(implant)).days / 30.44
    except Exception:
        return "", None
    pts = list(points) + list(range(36, 241, 12))
    return f"{min(pts, key=lambda m: abs(m - months))}MFU", round(months, 1)


def stim_params(d):
    """Aktive Gruppe je Hemisphäre aus Groups/Final."""
    out = []
    for g in (d.get("Groups") or {}).get("Final", []):
        ps = g.get("ProgramSettings", {})
        for prog in ps.get("SensingChannel", []) + ps.get("LeftHemisphere", {}).get("Programs", []) + ps.get("RightHemisphere", {}).get("Programs", []):
            el = [e["Electrode"].split(".")[-1] for e in prog.get("ElectrodeState", []) if "Case" not in e.get("Electrode", "") and e.get("ElectrodeStateResult", "").endswith("Negative")]
            amp = max([e.get("ElectrodeAmplitudeInMilliAmps", 0) for e in prog.get("ElectrodeState", [])] + [prog.get("AmplitudeInMilliAmps", 0)])
            out.append({"group": g.get("GroupId", "").split(".")[-1], "active": g.get("ActiveGroup", False),
                        "hemi": "L" if "Left" in prog.get("HemisphereLocation", prog.get("ProgramId", "")) else "R",
                        "rate_hz": ps.get("RateInHertz", prog.get("RateInHertz")), "pw_us": prog.get("PulseWidthInMicroSecond"),
                        "amp_ma": amp, "contacts": el, "sensing": (prog.get("SensingSetup") or {}).get("ChannelSignalResult", {}).get("Channel", "")})
    return out


def _level(electrodes):
    """['SenSight_1a','Sensight_1b','Sensight_1c'] -> '1'; einzelnes Segment -> '1a'."""
    tags = [e.split("_")[-1] for e in electrodes]
    nums = sorted({t[0] for t in tags if t and t[0].isdigit()})
    if len(tags) == 1:
        return tags[0]
    return "".join(nums)


def recordings(d):
    """Liste aller Aufnahmen. Jede: id, kind, start, fs, channels [(h,ch)], data [n_ch x n], ma (n) oder None, lfp, meta."""
    recs = []

    def group(blocks, kind):
        by = {}
        for b in blocks:
            by.setdefault(b["FirstPacketDateTime"], []).append(b)
        for i, (t, bs) in enumerate(sorted(by.items())):
            n = min(len(b["TimeDomainData"]) for b in bs)
            recs.append({"id": f"{kind}{i+1}", "kind": kind, "start": t, "fs": bs[0]["SampleRateInHz"],
                         "channels": [chname(b["Channel"]) for b in bs],
                         "data": np.array([b["TimeDomainData"][:n] for b in bs], float), "ma": None, "meta": {},
                         "t0": int(str(bs[0].get("TicksInMses", "0")).split(",")[0] or 0)})

    group(d.get("SenseChannelTests", []), "Survey")
    group(d.get("IndefiniteStreaming", []), "Indefinite")
    group(d.get("CalibrationTests", []), "Calibration")
    # BrainSense Streaming + passende LFP-Leistung/mA
    lfps = d.get("BrainSenseLfp", [])
    group(d.get("BrainSenseTimeDomain", []), "Streaming")
    for r in [r for r in recs if r["kind"] == "Streaming"]:
        st = parse_time(r["start"])
        best = None
        for l in lfps:
            if abs((parse_time(l["FirstPacketDateTime"]) - st).total_seconds()) < 5:
                best = l
                break
        n = r["data"].shape[1]
        ma = np.zeros(n)
        if best:
            hemis = [h for h in ("Left", "Right") if h in best["TherapySnapshot"]]
            H = hemis[0] if hemis else "Left"
            lt = np.array([q["TicksInMs"] for q in best["LfpData"]])
            lm = np.array([q[H]["mA"] for q in best["LfpData"]], float)
            lv = np.array([q[H]["LFP"] for q in best["LfpData"]], float)
            tt = r["t0"] + np.arange(n) * 1000.0 / r["fs"]
            idx = np.clip(np.searchsorted(lt, tt) - 1, 0, len(lt) - 1)
            ma = lm[idx]
            snap = best["TherapySnapshot"][H]
            r["lfp"] = {"t": ((lt - r["t0"]) / 1000.0).tolist(), "lfp": lv.tolist(), "ma": lm.tolist()}
            el = [e["Electrode"].split(".")[-1] for e in snap.get("ElectrodeState", []) if "Case" not in e["Electrode"]]
            r["meta"] = {"rate_hz": snap.get("RateInHertz"), "pw_us": snap.get("PulseWidthInMicroSecond"),
                         "sense_hz": snap.get("FrequencyInHertz"), "contacts": el, "level": _level(el),
                         "hemi": "L" if H == "Left" else "R", "group": best["TherapySnapshot"].get("ActiveGroup", "").split(".")[-1]}
        r["ma"] = ma
    for r in recs:
        r["dur"] = r["data"].shape[1] / r["fs"]
        ma = r["ma"]
        if ma is not None and ma.max() - ma.min() >= 0.5:
            r["suggest"] = {"task": "Ramping", "cond": "RampMedOff"}
        elif r["kind"] == "Calibration":
            r["suggest"] = {"task": "", "cond": "skip"}
        else:
            r["suggest"] = {"task": "Rest", "cond": "MedOffStimOn" if (ma is not None and ma.max() > 0) else "MedOffStimOff"}
    return recs


def device_status(d):
    return {chname(s["Channel"]): s["ArtifactStatus"].split(".")[-1] for s in d.get("MostRecentInSessionSignalCheck", [])}


def load(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return json.loads(path_or_bytes.decode("utf-8-sig"))
    with open(path_or_bytes, encoding="utf-8-sig") as f:
        return json.load(f)
