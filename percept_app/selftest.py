"""Selbsttest mit synthetischen Daten (keine Patientendaten): JSON -> BIDS -> Analyse -> PDF."""
import json, tempfile, sys
from pathlib import Path
import numpy as np

FS = 250


def _sig(n, beta=1.0, gamma=0.0, rng=None):
    rng = rng or np.random.default_rng(0)
    w = np.cumsum(rng.standard_normal(n)) * 0.05; w -= np.convolve(w, np.ones(250) / 250, "same")
    t = np.arange(n) / FS
    return (w + rng.standard_normal(n) * 0.5 + beta * 2 * np.sin(2 * np.pi * 20 * t + rng.uniform(0, 6)) * (1 + 0.3 * np.sin(2 * np.pi * 0.3 * t))
            + gamma * np.sin(2 * np.pi * 62.5 * t)).round(3).tolist()


def fake_json():
    rng = np.random.default_rng(1)
    chs = ["ZERO_THREE", "ONE_THREE", "ZERO_TWO"]
    survey = [{"Channel": f"SensingChannelDef.{c}_{h}", "FirstPacketDateTime": "2026-01-01T10:00:00.000Z", "SampleRateInHz": FS,
               "TicksInMses": "1000,", "GlobalPacketSizes": "", "TimeDomainData": _sig(FS * 21, 1.0, rng=rng)} for h in ("LEFT", "RIGHT") for c in chs]
    amps = np.repeat(np.arange(0, 4.5, 0.5), 12 * 2)  # 12 s pro Stufe, LFP 2 Hz
    n = len(amps) // 2 * FS
    ma_s = np.repeat(amps, FS // 2)[:n]
    td = np.concatenate([_sig(FS // 2, 1 - a / 4.5, 0.6 if a >= 3 else 0, rng) for a in amps])[:n] if False else None
    x = np.zeros(n); t = np.arange(n) / FS
    x += np.array(_sig(n, 0, rng=rng)) + 2 * (1 - ma_s / 4.5) * np.sin(2 * np.pi * 20 * t) + (ma_s >= 3) * 0.8 * np.sin(2 * np.pi * 62.5 * t)
    snap = {"RateInHertz": 125, "PulseWidthInMicroSecond": 60, "FrequencyInHertz": 20.0,
            "ElectrodeState": [{"Electrode": f"ElectrodeDef.SenSight_1{s}"} for s in "abc"] + [{"Electrode": "ElectrodeDef.Case"}]}
    lfp = [{"TicksInMs": 2000 + i * 500, "Left": {"LFP": int(1000 * (1 - a / 4.5)), "mA": float(a)}, "Right": {"LFP": 0, "mA": 0}} for i, a in enumerate(amps)]
    return {"SessionDate": "2026-04-01T10:00:00Z",
            "PatientInformation": {"Final": {"PatientFirstName": "Test", "PatientLastName": "Synthetisch", "PatientDateOfBirth": "", "PatientId": "X", "PatientGender": "PatientGenderDef.FEMALE"}},
            "DeviceInformation": {"Final": {"NeurostimulatorSerialNumber": "SYN0001", "ImplantDate": "2026-01-01T10:00:00Z"}},
            "SenseChannelTests": survey,
            "BrainSenseTimeDomain": [{"Channel": "SensingChannelDef.ZERO_TWO_LEFT", "FirstPacketDateTime": "2026-01-01T10:05:00.000Z", "SampleRateInHz": FS,
                                      "TicksInMses": "2000,", "TimeDomainData": x.round(3).tolist()}],
            "BrainSenseLfp": [{"Channel": "ZERO_TWO_LEFT", "FirstPacketDateTime": "2026-01-01T10:05:00.000Z", "TherapySnapshot": {"Left": snap, "ActiveGroup": "GroupIdDef.GROUP_A"}, "LfpData": lfp}],
            "MostRecentInSessionSignalCheck": [], "Groups": {"Final": []}}


def run():
    from . import io_json as J, store as S
    from .server import build
    raw = json.dumps(fake_json()).encode(); d = J.load(raw); recs = J.recordings(d)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "BIDS"
        S.save_session(root, raw, "fake.json", d, recs, {r["id"]: r["suggest"] for r in recs}, "sub-001", "3MFU", {})
        for lang in ("de", "fr", "en"):
            res = build(root, "sub-001", "3MFU", lang)
        assert (root / res["pdf"]).exists(), "PDF fehlt"
        L = res["hemis"]["L"]
        assert L["dbs_resp"] and abs(L["dbs_resp"]["f"] - 20) <= 3, L["dbs_resp"]
        assert L["gamma"] and L["gamma"]["ma"] == 3.0, L["gamma"]
        assert list((root / "derivatives" / "spm").rglob("*.dat")), "SPM fehlt"
        assert (S.keyroot(root) / "pseudonym_schluessel.xlsx").exists()
        src = next((root / "sourcedata").rglob("*.json")).read_text(encoding="utf-8")
        assert "Synthetisch" not in src, "Klarname in sourcedata"
    print("Selbsttest OK")


if __name__ == "__main__":
    run()
