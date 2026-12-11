"""Speichern: Schlüssel-Excel, Original/bereinigte JSON, BIDS (BrainVision), SPM, Analyse-Cache."""
import json, re, shutil, datetime as dt
from pathlib import Path
import numpy as np
import pybv
from scipy.io import savemat
from openpyxl import Workbook, load_workbook
from . import io_json as J

KEY_COLS = ["sub", "Nachname", "Vorname", "Geburtsdatum", "Geschlecht", "PatientId", "Seriennummer", "Implantationsdatum"]
SES_COLS = ["sub", "ses", "Datum", "Datei", "Aufnahmen"]
ACQ = {"MedOffStimOff": "MedOffStimOff", "MedOffStimOn": "MedOffStimOn", "MedOnStimOff": "MedOnStimOff",
       "MedOnStimOn": "MedOnStimOn", "RampMedOff": "MedOff", "RampMedOn": "MedOn"}


def keyroot(root):
    return Path(root).parent / (Path(root).name + "_Schluessel")


def _wb(root):
    p = keyroot(root) / "pseudonym_schluessel.xlsx"
    if p.exists():
        return load_workbook(p), p
    wb = Workbook(); ws = wb.active; ws.title = "Patientinnen"; ws.append(KEY_COLS)
    wb.create_sheet("Sessions").append(SES_COLS)
    p.parent.mkdir(parents=True, exist_ok=True)
    return wb, p


def patients(root):
    wb, _ = _wb(root)
    rows = list(wb["Patientinnen"].iter_rows(min_row=2, values_only=True))
    return [dict(zip(KEY_COLS, r)) for r in rows if r and r[0]]


def match_patient(root, info):
    for p in patients(root):
        if info.get("serial") and p["Seriennummer"] == info["serial"]:
            return p["sub"]
    return None


def new_sub(root):
    nums = [int(p["sub"].split("-")[1]) for p in patients(root) if re.match(r"sub-\d+$", str(p["sub"]))]
    return f"sub-{(max(nums) + 1 if nums else 1):03d}"


def register(root, sub, info, ses, fname, n_rec):
    wb, p = _wb(root)
    ws = wb["Patientinnen"]
    if sub not in [r[0] for r in ws.iter_rows(min_row=2, values_only=True)]:
        ws.append([sub, info["last"], info["first"], info["dob"], info["gender"], info["pid"], info["serial"], info["implant"]])
    wb["Sessions"].append([sub, ses, info["session"], fname, n_rec])
    wb.save(p)


def clear_name(root, sub):
    for p in patients(root):
        if p["sub"] == sub:
            return f"{(p['Nachname'] or '').upper()}, {p['Vorname'] or ''}".strip(", ")
    return sub


def _label(s):
    return re.sub(r"[^A-Za-z0-9]", "", s or "") or "Task"


def _tsv(path, header, rows, append=True):
    new = not path.exists() or not append
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        if new:
            f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(str(v) for v in r) + "\n")


def _next_run(folder, stem):
    runs = [int(m.group(1)) for p in folder.glob(stem + "_run-*_ieeg.vhdr") if (m := re.search(r"_run-(\d+)_", p.name))]
    return max(runs) + 1 if runs else 1


def write_spm(path_mat, data, fs, ch_names, events):
    """SPM12-MEEG-Struktur (altes data.fnamedat-Format, wird von SPM beim Laden konvertiert) + .dat float32."""
    path_mat.parent.mkdir(parents=True, exist_ok=True)
    dat = path_mat.with_suffix(".dat")
    data.astype("<f4").T.tofile(dat)  # SPM: Kanäle schnellster Index
    chans = np.array([(n, 0, "LFP", "uV", np.nan, np.nan) for n in ch_names],
                     dtype=[("label", object), ("bad", float), ("type", object), ("units", object), ("X_plot2D", float), ("Y_plot2D", float)])
    ev = np.array([(e["type"], e["value"], e["time"], 0.0) for e in events] or [("none", 0.0, 0.0, 0.0)],
                  dtype=[("type", object), ("value", float), ("time", float), ("duration", float)])
    D = {"type": "continuous", "Nsamples": float(data.shape[1]), "Fsample": float(fs), "timeOnset": 0.0,
         "trials": {"label": "Undefined", "events": ev, "onset": 0.0, "bad": 0.0, "tag": [], "repl": 1.0},
         "channels": chans, "data": {"fnamedat": dat.name, "datatype": "float32-le", "scale": np.ones((len(ch_names), 1, 1))},
         "fname": path_mat.name, "path": str(path_mat.parent), "sensors": {}, "fiducials": {},
         "transform": {"ID": "time"}, "condlist": np.array(["Undefined"], dtype=object), "montage": {"M": [], "cur": 0.0},
         "history": {}, "other": {"source": "percept_app, Rohdaten unverändert"}}
    savemat(path_mat, {"D": D}, long_field_names=True)


def save_session(root, raw_bytes, src_name, d, recs, assign, sub, ses, meta):
    """assign: {rec_id: {cond, task, movement, run?, clin_eff, clin_side, side_type}}"""
    root = Path(root); info = J.patient_info(d)
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    kr = keyroot(root) / "original_json"; kr.mkdir(parents=True, exist_ok=True)
    (kr / f"{sub}_ses-{ses}_{stamp}_{Path(src_name).name}").write_bytes(raw_bytes)
    src = root / "sourcedata" / sub / f"ses-{ses}"; src.mkdir(parents=True, exist_ok=True)
    (src / f"{sub}_ses-{ses}_{stamp}_percept.json").write_text(json.dumps(J.sanitize(d)), encoding="utf-8")
    ieeg = root / sub / f"ses-{ses}" / "ieeg"; ieeg.mkdir(parents=True, exist_ok=True)
    cache = root / "derivatives" / "percept-report" / sub / f"ses-{ses}" / "cache"; cache.mkdir(parents=True, exist_ok=True)
    stim = J.stim_params(d); devst = {f"{h} {c}": v for (h, c), v in J.device_status(d).items()}
    written = []
    for r in recs:
        a = assign.get(r["id"])
        if not a or a.get("cond") in (None, "", "skip"):
            continue
        cond = a["cond"]; task = _label(a.get("task") or ("Ramping" if cond.startswith("Ramp") else "Rest"))
        acq = ACQ.get(cond, _label(cond))
        if cond.startswith("Ramp"):
            acq += f"{r['meta'].get('hemi', r['channels'][0][0])}{r['meta'].get('level', '')}"
        if r["kind"] in ("Survey", "Indefinite"):
            acq += r["kind"]
        stem = f"{sub}_ses-{ses}_task-{task}_acq-{acq}"
        run = _next_run(ieeg, stem); base = f"{stem}_run-{run:02d}"
        names = [f"{h}_{c}" for h, c in r["channels"]]
        pybv.write_brainvision(data=r["data"] * 1e-6, sfreq=r["fs"], ch_names=names, fname_base=base + "_ieeg",
                               folder_out=str(ieeg), unit="µV", overwrite=True)
        events = []
        if r["ma"] is not None:
            ch = np.r_[0, np.flatnonzero(np.diff(r["ma"]) != 0) + 1]
            events = [{"type": "stim_mA", "value": float(r["ma"][i]), "time": i / r["fs"]} for i in ch]
        _tsv(ieeg / f"{base}_events.tsv", ["onset", "duration", "trial_type", "value"],
             [(f"{e['time']:.3f}", "n/a", e["type"], e["value"]) for e in events], append=False)
        _tsv(ieeg / f"{base}_channels.tsv", ["name", "type", "units", "low_cutoff", "high_cutoff", "status", "status_description"],
             [(n, "LFP", "µV", 1, 100, "bad" if devst.get(n.replace("_", " "), "ARTIFACT_NOT_PRESENT") != "ARTIFACT_NOT_PRESENT" else "good",
               devst.get(n.replace("_", " "), "n/a")) for n in names], append=False)
        side = {"TaskName": task, "SamplingFrequency": r["fs"], "PowerLineFrequency": 50, "iEEGReference": "bipolar",
                "Manufacturer": "Medtronic", "ManufacturersModelName": "Percept PC", "SoftwareFilters": "n/a",
                "RecordingDuration": round(r["dur"], 2), "RecordingType": "continuous",
                "PerceptRecordingType": r["kind"], "Condition": cond, "Movement": bool(a.get("movement")),
                "StimulationThisRecording": r["meta"], "StimulationGroups": stim, "ConditionDetails": meta,
                "ClinicalThresholds": {k: a.get(k) for k in ("clin_eff", "clin_side", "side_type") if a.get(k) not in (None, "")}}
        (ieeg / f"{base}_ieeg.json").write_text(json.dumps(side, indent=1, ensure_ascii=False), encoding="utf-8")
        _tsv(root / sub / f"ses-{ses}" / f"{sub}_ses-{ses}_scans.tsv", ["filename", "acq_time"], [(f"ieeg/{base}_ieeg.vhdr", r["start"])])
        write_spm(root / "derivatives" / "spm" / sub / f"ses-{ses}" / f"{base}.mat", r["data"], r["fs"], names, events)
        np.savez_compressed(cache / f"{base}.npz", data=r["data"], fs=r["fs"], names=np.array(names),
                            ma=r["ma"] if r["ma"] is not None else np.array([]), kind=r["kind"], cond=cond, task=task,
                            movement=bool(a.get("movement")), meta=json.dumps(r["meta"]), lfp=json.dumps(r.get("lfp", {})),
                            clin=json.dumps({k: a.get(k) for k in ("clin_eff", "clin_side", "side_type")}), condmeta=json.dumps(meta))
        written.append(base)
    dj = cache / "device.json"
    old = json.loads(dj.read_text(encoding="utf-8")) if dj.exists() else {}
    status = dict(old.get("status", {})); status.update(devst)
    dj.write_text(json.dumps({"status": status, "stim": stim, "implant": info["implant"],
                              "session": min(filter(None, [old.get("session"), info["session"]]))}), encoding="utf-8")
    # Datensatz-Dateien
    dd = root / "dataset_description.json"
    if not dd.exists():
        dd.write_text(json.dumps({"Name": "PERCEPT aDBS", "BIDSVersion": "1.9.0", "DatasetType": "raw"}, indent=1), encoding="utf-8")
    pt = root / "participants.tsv"
    if sub not in (pt.read_text(encoding="utf-8") if pt.exists() else ""):
        _tsv(pt, ["participant_id", "sex"], [(sub, info["gender"][:1] or "n/a")])
    _tsv(root / sub / f"{sub}_sessions.tsv", ["session_id", "acq_time"], [(f"ses-{ses}", info["session"])])
    register(root, sub, info, ses, src_name, len(written))
    return written
