"""Erzeugt `data/zks_frozen.json`: die eingefrorenen Messreihen der Demo (Raster mit 450 Instanzen, α-T-Sweep, Verteilungsformen).

Aufruf (aus dem Demo-Ordner, höchstens ein Rechenprozess, OMP_NUM_THREADS=1):
    python tools/zks_make_tables.py            # rechnet alles neu und schreibt die Datei (einige Minuten)
    python tools/zks_make_tables.py --check    # rechnet alles neu und vergleicht mit der Datei (Band, keine Bit-Gleichheit); Ausgang 1 bei Abweichung
    python tools/zks_make_tables.py --check --stichprobe 25   # jede 25. Instanz je Reihe (schnell, für die Kontrolle nach einer Änderung)

Entscheidungsregeln, vor dem Lauf festgelegt (siehe README, „Wie gemessen wird“):
 • „betroffen“ heißt: die Lücke der Teilbaum-Neuplanung liegt bei BEIDEN Gleichstandsauflösungen (zweites Ziel +1e-6 und −1e-6) über 1e-6.
 • Raster: Zufalls-Seeds 1001 bis 1450 (T, L, rho, cv aus dem Seed gezogen), α = 0,5 / 0,8 / 0,9. Sweep: Seeds 2001 bis 2030 je T = 2 bis 5, 7 Werte α.
   Formen: Seeds 4001 bis 4060, Gauß-Hermite gegen gleiche Gewichte. Die Seeds sind die der Vormessung, die Zahlen werden hier neu gerechnet."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import highspy  # noqa: E402

import zks_constants as C  # noqa: E402
import zks_evaluation as E  # noqa: E402
import zks_lp  # noqa: E402

DATEI = ROOT / C.FROZEN_DATEI
# Felder, die nur den Plan selbst betreffen (bei Gleichstand plattformabhängig) und nicht verglichen werden:
NICHT_VERGLEICHEN = {"pd"}


def runde(obj):
    """Rekursiv: numpy-Zahlen in Python-Zahlen, Gleitkommazahlen auf 9 signifikante Stellen (Dateigröße)."""
    if isinstance(obj, dict):
        return {str(k): runde(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [runde(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float("%.9g" % float(obj))
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def rechne(stichprobe: int = 1, log=print):
    t0 = time.time()
    raster, sweep, formen = [], [], []
    seeds = C.RASTER_SEEDS[:: max(stichprobe, 1)]
    for i, s in enumerate(seeds):
        raster.append(runde(E.messe_instanz_raster(s)))
        if i % 50 == 0:
            log(f"Raster {i + 1}/{len(seeds)} ({time.time() - t0:.0f} s, {zks_lp.ZAEHLER['lp']} LPs)")
    for T in C.SWEEP_T:
        for s in C.SWEEP_SEEDS[:: max(stichprobe, 1)]:
            sweep.append(runde(E.messe_instanz_sweep(s, T)))
        log(f"Sweep T = {T} fertig ({time.time() - t0:.0f} s, {zks_lp.ZAEHLER['lp']} LPs)")
    for form in (0, 1):
        for s in C.FORMEN_SEEDS[:: max(stichprobe, 1)]:
            formen.append(runde(E.messe_instanz_form(s, form)))
        log(f"Form {form} fertig ({time.time() - t0:.0f} s, {zks_lp.ZAEHLER['lp']} LPs)")
    meta = {"hinweis": "erzeugt von tools/zks_make_tables.py; Zahlen auf 9 signifikante Stellen gerundet", "highspy": getattr(highspy, "__version__", "1.16.1"),
            "tol": C.TOL_LUECKE, "zweites_ziel": C.ZWEITES_ZIEL, "alphas_raster": list(C.ALPHAS_RASTER), "alphas_sweep": list(C.SWEEP_ALPHAS),
            "raster_seeds": [C.RASTER_SEEDS[0], C.RASTER_SEEDS[-1]], "sweep_seeds": [C.SWEEP_SEEDS[0], C.SWEEP_SEEDS[-1]], "formen_seeds": [C.FORMEN_SEEDS[0], C.FORMEN_SEEDS[-1]],
            "lps": zks_lp.ZAEHLER["lp"], "sekunden": round(time.time() - t0)}
    return {"meta": meta, "raster": raster, "sweep": sweep, "formen": formen}


def abweichungen(neu, alt, pfad="", tol=1e-6, out=None):
    """Alle Stellen, an denen `neu` und `alt` im Band (relativ und absolut tol) voneinander abweichen."""
    out = [] if out is None else out
    if isinstance(neu, dict):
        for k in neu:
            if k in NICHT_VERGLEICHEN:
                continue
            if k not in alt:
                out.append(f"{pfad}/{k}: fehlt in der Datei")
            else:
                abweichungen(neu[k], alt[k], f"{pfad}/{k}", tol, out)
    elif isinstance(neu, list):
        if len(neu) != len(alt):
            out.append(f"{pfad}: Länge {len(neu)} gegen {len(alt)}")
        else:
            for i, (a, b) in enumerate(zip(neu, alt)):
                abweichungen(a, b, f"{pfad}[{i}]", tol, out)
    elif isinstance(neu, float) or isinstance(alt, float):
        if abs(neu - alt) > tol * (1 + abs(alt)):
            out.append(f"{pfad}: {neu!r} gegen {alt!r}")
    elif neu != alt:
        out.append(f"{pfad}: {neu!r} gegen {alt!r}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="neu rechnen und mit data/zks_frozen.json vergleichen, nichts schreiben")
    ap.add_argument("--stichprobe", type=int, default=1, help="nur jede n-te Instanz je Reihe (mit --check)")
    args = ap.parse_args()
    neu = rechne(args.stichprobe if args.check else 1)
    if not args.check:
        DATEI.parent.mkdir(exist_ok=True)
        DATEI.write_text(json.dumps(neu, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"geschrieben: {DATEI} ({DATEI.stat().st_size / 1024:.0f} KB, {neu['meta']['lps']} LPs, {neu['meta']['sekunden']} s)")
        return 0
    alt = json.loads(DATEI.read_text(encoding="utf-8"))
    schlecht = []
    for reihe in ("raster", "sweep", "formen"):
        schluessel = {"raster": ("seed",), "sweep": ("seed", "T"), "formen": ("seed", "form")}[reihe]
        index = {tuple(r[k] for k in schluessel): r for r in alt[reihe]}
        for r in neu[reihe]:
            ref = index.get(tuple(r[k] for k in schluessel))
            if ref is None:
                schlecht.append(f"{reihe}: {r['seed']} fehlt in der Datei")
            else:
                schlecht += [f"{reihe} {r['seed']}{p}" for p in [a for a in abweichungen(r, ref)]]
    print("Prüfung:", "keine Abweichung" if not schlecht else f"{len(schlecht)} Abweichungen")
    for s in schlecht[:20]:
        print("  ", s)
    return 1 if schlecht else 0


if __name__ == "__main__":
    sys.exit(main())
