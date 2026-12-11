"""Lokaler Server (nur 127.0.0.1) + Browser-Oberfläche. Kein Internet nötig."""
import json, os, sys, uuid, threading, webbrowser, traceback, subprocess
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote
import numpy as np
from . import io_json as J, store as S, session as SS, figures as F, __version__

CFG = Path.home() / ".percept_app.json"
UPLOADS = {}


def static_dir():
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).parent.parent))
    return base / "percept_app" / "static"


def cfg():
    c = {"root": str(Path.home() / "Documents" / "PERCEPT_BIDS"), "lang": "de"}
    if CFG.exists():
        c.update(json.loads(CFG.read_text(encoding="utf-8")))
    return c


def out_dir(root, sub, ses):
    return Path(root) / "derivatives" / "percept-report" / sub / f"ses-{ses}"


def build(root, sub, ses, lang, overrides=None):
    res = SS.analyze(root, sub, ses, overrides)
    od = out_dir(root, sub, ses)
    F.figures(res, od, lang)
    pdf = od / f"{sub}_ses-{ses}_report.pdf"
    F.pdf(res, pdf, lang, S.clear_name(root, sub))
    res["pdf"] = str(pdf.relative_to(root)).replace("\\", "/")
    return res


def mini(r):
    from .analysis import psd, highpass
    x = highpass(r["data"][0], r["fs"]); f, p = psd([x], r["fs"])
    m = (f >= 2) & (f <= 60)
    return {"f": f[m].tolist(), "p": p[m].tolist()}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def _body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, (static_dir() / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/config":
                c = cfg(); c["version"] = __version__
                return self._send(200, c)
            if u.path == "/api/sessions":
                base = Path(cfg()["root"]) / "derivatives" / "percept-report"
                out = sorted(f"{p.parent.parent.name}/{p.parent.name[4:]}" for p in base.glob("sub-*/ses-*/cache")) if base.exists() else []
                return self._send(200, out)
            if u.path == "/api/results":
                c = cfg(); res = build(c["root"], q["sub"], q["ses"], q.get("lang", c["lang"]))
                return self._send(200, res)
            if u.path == "/file":
                root = Path(cfg()["root"]).resolve(); p = (root / unquote(q["p"])).resolve()
                if root not in p.parents or not p.exists():
                    return self._send(404, {"error": "not found"})
                ct = {".pdf": "application/pdf", ".png": "image/png", ".svg": "image/svg+xml"}.get(p.suffix, "application/octet-stream")
                return self._send(200, p.read_bytes(), ct)
            self._send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc(); self._send(500, {"error": str(e)})

    def do_POST(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/config":
                c = cfg(); c.update(json.loads(self._body())); CFG.write_text(json.dumps(c), encoding="utf-8")
                return self._send(200, c)
            if u.path == "/api/upload":
                raw = self._body(); d = J.load(raw); recs = J.recordings(d); info = J.patient_info(d)
                tok = uuid.uuid4().hex; UPLOADS[tok] = (raw, q.get("name", "upload.json"), d, recs)
                root = cfg()["root"]; ses, months = J.suggest_ses(info["implant"], info["session"])
                matched = S.match_patient(root, info)
                return self._send(200, {
                    "token": tok, "session": info["session"], "implant": info["implant"], "months": months, "ses": ses,
                    "matched": matched, "newsub": S.new_sub(root), "subs": [p["sub"] for p in S.patients(root)],
                    "name": f"{info['last']}, {info['first']}".strip(", "), "stim": J.stim_params(d),
                    "status": {f"{h} {c}": v for (h, c), v in J.device_status(d).items()},
                    "recs": [{"id": r["id"], "kind": r["kind"], "channels": [f"{h} {c}" for h, c in r["channels"]], "dur": round(r["dur"], 1),
                              "start": r["start"], "ma": None if r["ma"] is None else [float(r["ma"].min()), float(r["ma"].max())],
                              "level": r["meta"].get("level"), "suggest": r["suggest"], "mini": mini(r)} for r in recs]})
            if u.path == "/api/save":
                b = json.loads(self._body()); root = cfg()["root"]
                for fdesc in b.get("files") or [{"token": b["token"], "assign": b["assign"], "meta": b.get("meta", {})}]:
                    raw, name, d, recs = UPLOADS[fdesc["token"]]
                    S.save_session(root, raw, name, d, recs, fdesc["assign"], b["sub"], b["ses"], fdesc.get("meta", {}))
                return self._send(200, build(root, b["sub"], b["ses"], b.get("lang", "de")))
            if u.path == "/api/override":
                b = json.loads(self._body()); root = cfg()["root"]
                return self._send(200, build(root, b["sub"], b["ses"], b.get("lang", "de"), b["overrides"]))
            if u.path == "/api/open":
                p = Path(cfg()["root"]) / q.get("p", "")
                p = p if p.exists() else Path(cfg()["root"])
                if sys.platform.startswith("win"):
                    os.startfile(p)
                else:
                    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(p)])
                return self._send(200, {"ok": True})
            self._send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc(); self._send(500, {"error": str(e)})


def main(open_browser=True, port=0):
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Percept-App läuft: {url}  (Fenster offen lassen; Strg+C beendet)", flush=True)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
