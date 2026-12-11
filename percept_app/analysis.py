"""Spektren und Detektionsregeln (siehe MOC: Analysen und Detektionsregeln)."""
import numpy as np
from scipy.signal import welch, butter, sosfiltfilt, medfilt, find_peaks

BETA = (13, 35)
SEARCH = (8, 35)
COND_ORDER = ["MedOffStimOff", "MedOffStimOn", "MedOnStimOff", "MedOnStimOn"]


def highpass(x, fs):
    return sosfiltfilt(butter(2, 1, "highpass", fs=fs, output="sos"), x)


def clean_windows(x, fs, win=1.0):
    """Maske 1-s-Fenster ohne Ausreißer (Bewegungs-/Sprungartefakte)."""
    n = int(fs * win); k = len(x) // n
    if k == 0:
        return np.ones(len(x), bool), 0.0
    r = np.array([np.std(x[i * n:(i + 1) * n]) for i in range(k)])
    med = np.median(r); mad = np.median(np.abs(r - med)) / 0.6745 + 1e-12
    bad = r > med + 5 * mad
    m = np.ones(len(x), bool)
    for i in np.where(bad)[0]:
        m[i * n:(i + 1) * n] = False
    return m, float(bad.mean() * 100)


def psd(segs, fs, nper=None):
    """Gewichtetes Welch-Mittel über mehrere Segmente."""
    nper = nper or int(fs)
    ps, w, f = [], [], None
    for s in segs:
        if len(s) < nper:
            continue
        f, p = welch(s - np.mean(s), fs=fs, nperseg=nper, noverlap=nper // 2, window="hann")
        ps.append(p); w.append(len(s))
    if not ps:
        return None, None
    return f, np.average(ps, axis=0, weights=w)


def segments(x, mask, min_len):
    """Zusammenhängende saubere Abschnitte."""
    out, s = [], None
    for i, ok in enumerate(np.append(mask, False)):
        if ok and s is None:
            s = i
        elif not ok and s is not None:
            if i - s >= min_len:
                out.append(x[s:i])
            s = None
    return out


def periodic_peak(f, p, lo=BETA[0], hi=BETA[1]):
    """Peak nach Abzug des aperiodischen 1/f-Anteils (Fit auf 3-7 und 40-47 Hz)."""
    m = ((f >= 3) & (f <= 7)) | ((f >= 40) & (f <= 47))
    c = np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)
    res = np.full_like(p, -np.inf)
    ok = f > 0
    res[ok] = np.log10(p[ok]) - np.polyval(c, np.log10(f[ok]))
    b = (f >= lo) & (f <= hi)
    i = np.argmax(res[b])
    return float(f[b][i]), float(res[b][i])


def smooth(v, k=5):
    return np.convolve(v, np.ones(k) / k, "same")


def band_power(f, p, fc, half=2.5):
    b = (f >= fc - half) & (f <= fc + half)
    return float(np.trapezoid(p[b], f[b]) if hasattr(np, "trapezoid") else np.trapz(p[b], f[b]))


def plateaus(ma, fs, min_s=8.0, skip_s=2.0, step=0.5):
    """Klinische Stufen: konstante mA, Vielfache von 0,5 mA, >= 8 s. Liefert {mA: [(a,b), ...]}."""
    out = {}
    if ma is None:
        return out
    ch = np.flatnonzero(np.diff(ma) != 0) + 1
    starts = np.r_[0, ch]; ends = np.r_[ch, len(ma)]
    for a, b in zip(starts, ends):
        v = round(float(ma[a]), 2)
        if (b - a) / fs < min_s or abs(v / step - round(v / step)) > 1e-6:
            continue
        out.setdefault(v, []).append((a + int(skip_s * fs), b))
    return out


def ecg_check(x, fs):
    y = x - medfilt(x, 25 if fs <= 300 else 51)
    thr = 5 * np.median(np.abs(y)) / 0.6745
    pk, _ = find_peaks(np.abs(y), height=thr, distance=int(0.33 * fs))
    if len(pk) < 10:
        return False
    isi = np.diff(pk) / fs; med = np.median(isi)
    return bool(0.4 < med < 1.5 and np.mean(np.abs(isi - med) < 0.15 * med) > 0.6)


def gamma_db(f, p, stim_hz):
    g = stim_hz / 2
    b = (f >= g - 1) & (f <= g + 1)
    nb = ((f >= g - 7) & (f <= g - 3)) | ((f >= g + 3) & (f <= g + 7))
    if not b.any() or not nb.any():
        return 0.0
    return float(10 * np.log10(p[b].max() / np.mean(p[nb])))


def resp_freq(f, p_ref, p_eff, lo=SEARCH[0] + 2, hi=SEARCH[1]):
    """Frequenz mit stärkster Abnahme (dB, geglättet) von p_ref nach p_eff."""
    d = smooth(10 * np.log10(p_eff / p_ref), 7)
    b = (f >= lo) & (f <= hi)
    i = np.argmin(np.where(b, d, np.inf))
    return float(f[i]), float(d[i])


def _resid(f, p):
    m = ((f >= 3) & (f <= 7)) | ((f >= 40) & (f <= 47))
    c = np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)
    r = np.full_like(p, -np.inf); ok = f > 0
    r[ok] = np.log10(p[ok]) - np.polyval(c, np.log10(f[ok]))
    return np.convolve(r, np.ones(3) / 3, "same")


def periodic_peaks(f, p, lo, hi, min_res=0.1):
    """Lokale Maxima über dem 1/f-Fit (>= ~1 dB), nicht am Bandrand."""
    r = _resid(f, p); out = []
    for i in range(1, len(f) - 1):
        if lo < f[i] < hi and r[i] >= min_res and r[i] >= r[i - 1] and r[i] > r[i + 1]:
            out.append((float(f[i]), float(r[i])))
    return out


def residual_at(f, p, fx):
    return float(_resid(f, p)[np.argmin(abs(f - fx))])


def db_at(f, pref, peff, fx, half=1.5):
    b = (f >= fx - half) & (f <= fx + half)
    return float(10 * np.log10(peff[b].mean() / pref[b].mean()))
