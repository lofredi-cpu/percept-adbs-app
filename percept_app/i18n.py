"""Texte DE / EN / FR."""
T = {
 "de": dict(title="aDBS-Vorbereitung · Percept", cond="Konditionen", ramp="Amplitude", missing="fehlt", hz="Frequenz (Hz)", pw="Leistung (µV²/Hz)",
   peak="Beta-Peak", dbs="DBS-resp.", med="Med-resp.", bmax="Beta max", bmin="Beta min", thr="Schwelle", gam="Gamma", art="Artefakte", none="keins",
   left="Links", right="Rechts", move="Bewegung", weeks="Wo.", post="nach OP", at="ab", level="Ebene", have="Vorhanden", miss="Fehlt", stim="Stimulation",
   move_low="Bewegung < untere Schwelle", bunit="Beta max/min: Bandleistung (µV²) ± 2,5 Hz um DBS-resp., Kondition Med/Stim.",
   meth="Welch 1 s, Hann, 50 %; Rest: Indefinite > Streaming (falls länger) > Survey; Ramping-Stufen ≥ 8 s, 0,5 mA; Gamma = Peak bei Stim/2 ≥ 6 dB.",
   ldopa_mg="L-Dopa mg", ldopa_min="min seit L-Dopa", washout_h="Washout h", dbs_min="DBS ON/OFF min", examiner="Untersucherin", note="Bemerkung"),
 "en": dict(title="aDBS preparation · Percept", cond="Conditions", ramp="Amplitude", missing="missing", hz="Frequency (Hz)", pw="Power (µV²/Hz)",
   peak="Beta peak", dbs="DBS-resp.", med="Med-resp.", bmax="Beta max", bmin="Beta min", thr="Threshold", gam="Gamma", art="Artefacts", none="none",
   left="Left", right="Right", move="Movement", weeks="wk", post="post-op", at="from", level="level", have="Available", miss="Missing", stim="Stimulation",
   move_low="movement < lower threshold", bunit="Beta max/min: band power (µV²) ± 2.5 Hz around DBS-resp., condition Med/Stim.",
   meth="Welch 1 s, Hann, 50 %; rest: indefinite > streaming (if longer) > survey; ramping steps ≥ 8 s, 0.5 mA; gamma = peak at stim/2 ≥ 6 dB.",
   ldopa_mg="L-dopa mg", ldopa_min="min since L-dopa", washout_h="washout h", dbs_min="DBS ON/OFF min", examiner="examiner", note="note"),
 "fr": dict(title="Préparation aDBS · Percept", cond="Conditions", ramp="Amplitude", missing="manquant", hz="Fréquence (Hz)", pw="Puissance (µV²/Hz)",
   peak="Pic bêta", dbs="Rép. DBS", med="Rép. méd.", bmax="Bêta max", bmin="Bêta min", thr="Seuil", gam="Gamma", art="Artefacts", none="aucun",
   left="Gauche", right="Droite", move="Mouvement", weeks="sem.", post="post-op", at="dès", level="niveau", have="Disponible", miss="Manquant", stim="Stimulation",
   move_low="mouvement < seuil inférieur", bunit="Bêta max/min : puissance de bande (µV²) ± 2,5 Hz autour de rép. DBS, condition Méd/Stim.",
   meth="Welch 1 s, Hann, 50 %; repos : indefinite > streaming (si plus long) > survey; paliers ≥ 8 s, 0,5 mA; gamma = pic à stim/2 ≥ 6 dB.",
   ldopa_mg="L-dopa mg", ldopa_min="min depuis L-dopa", washout_h="sevrage h", dbs_min="DBS ON/OFF min", examiner="examinatrice", note="remarque"),
}
ART = {"de": {"IMPEDANCE_FAILURE": "Impedanzfehler", "SQC_ARTIFACT_PRESENT": "Signalartefakt", "ECG": "EKG", "Move": "Bewegung", "Artefakt": "Artefakt", "Stim": "Stim"},
       "en": {"IMPEDANCE_FAILURE": "impedance failure", "SQC_ARTIFACT_PRESENT": "signal artefact", "ECG": "ECG", "Move": "movement", "Artefakt": "artefact", "Stim": "stim"},
       "fr": {"IMPEDANCE_FAILURE": "défaut d’impédance", "SQC_ARTIFACT_PRESENT": "artefact de signal", "ECG": "ECG", "Move": "mouvement", "Artefakt": "artefact", "Stim": "stim"}}


def fmt(x, lang, d=1):
    s = f"{float(x):.{d}f}"
    return s if lang == "en" else s.replace(".", ",")


def cond_label(c, lang, short=False):
    t = T[lang]
    if c == "Move" or c.startswith("Move"):
        return t["move"]
    if c.startswith("Ramp"):
        return f"Ramping Med {'OFF' if 'Off' in c else 'ON'}"
    med = "OFF" if c.startswith("MedOff") else "ON"; st = "OFF" if c.endswith("StimOff") else "ON"
    return f"{med}/{st}" if short else f"Med {med} / Stim {st}"


def art_lines(arts, lang):
    """['0-2: IMPEDANCE_FAILURE', '0-3: IMPEDANCE_FAILURE', '1-3: ECG'] -> ['Impedanzfehler 0-2, 0-3', 'EKG 1-3']"""
    by = {}
    for a in arts:
        ch, what = a.split(": ", 1)
        key = what.split()[0]; extra = what[len(key):].strip()
        by.setdefault(ART[lang].get(key, key), []).append(ch + (f" {extra}" if extra else ""))
    return [f"{k} {', '.join(v)}" for k, v in by.items()]


def date(iso, lang):
    if not iso or lang == "en":
        return iso
    y, m, d = iso[:10].split("-")
    return f"{d}.{m}.{y}"
