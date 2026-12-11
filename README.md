# Percept aDBS – Offline-Auswertung

Lädt Medtronic-Percept-JSON-Dateien, pseudonymisiert sie, speichert BIDS-konform und erstellt Abbildungen sowie eine 1-seitige klinische PDF (DE/EN/FR). Läuft komplett offline; nichts verlässt den Rechner.

## Starten
1. `PerceptApp.exe` herunterladen (GitHub → Actions → letzter Lauf → Artefakt *PerceptApp-windows*).
2. Doppelklick. Ein schwarzes Fenster öffnet sich (offen lassen), der Browser zeigt die Oberfläche unter `http://127.0.0.1:…`.
3. Oben den BIDS-Ordner wählen (Standard: `Dokumente\PERCEPT_BIDS`). Der Schlüsselordner mit Klarnamen liegt daneben: `PERCEPT_BIDS_Schluessel`.

Der erste Start dauert 10–20 s (die exe entpackt sich).

## Ablauf
1. **JSON laden** – eine oder mehrere Dateien auf einmal, per Ziehen oder Auswahl. L-Dopa- und DBS-Zeiten werden pro Datei eingetragen.
2. **Patientin, Zeitpunkt, Konditionen** – Patientin wird über die Seriennummer erkannt, Zeitpunkt aus dem Implantationsdatum vorgeschlagen. Pro Aufnahme Kondition, Aufgabe (frei), Bewegung und beim Ramping die klinischen Schwellen eintragen. *Speichern und auswerten.*
3. **Prüfen und korrigieren** – Werte per Klick ins Spektrum oder als Zahl ändern, *Übernehmen*. Die PDF zeigt nur den gültigen Wert als Markierung.

Weitere Sessions zum selben Zeitpunkt einfach erneut laden: sie landen im selben `ses-`Ordner und die PDF wird mit allen Konditionen neu erstellt.

## Ausgaben
| Ort | Inhalt |
| --- | --- |
| `PERCEPT_BIDS_Schluessel/` | `pseudonym_schluessel.xlsx` (Klarnamen), `original_json/` |
| `sourcedata/` | JSON ohne Namensfelder |
| `sub-*/ses-*/ieeg/` | Rohdaten BrainVision + `_channels.tsv`, `_events.tsv` (mA-Stufen), `_ieeg.json` |
| `derivatives/spm/` | SPM12 `.mat/.dat`, Rohdaten unverändert |
| `derivatives/percept-report/.../figures/` | `.png`, `.svg`, `_plotdata.mat` |
| `derivatives/percept-report/.../*_report.pdf` | 1-Seiten-Zusammenfassung (mit Klarname, bleibt lokal) |

Optional mit MATLAB: `matlab/make_fig.m` erzeugt `.fig` aus den `_plotdata.mat`.

**SPM:** Die `.mat/.dat` werden ohne MATLAB geschrieben (SPM12-Format mit `data.fnamedat`). Bitte einmal mit `D = spm_eeg_load('...mat')` prüfen, sobald MATLAB verfügbar ist.

## Entwicklung
```
pip install -r requirements.txt
python run_percept.py            # Oberfläche
python run_percept.py --selftest # Test mit synthetischen Daten
pyinstaller percept_app.spec     # exe bauen (auf Windows)
```
Die Windows-exe baut GitHub Actions bei jedem Push (`.github/workflows/build.yml`).
