"""Kriterien und Bewertung einer Politik: CVaR, Pfadkosten, Pfad-CVaR, verschachteltes CVaR, Erwartungswert, Worst-Fall.

Der gelieferte Plan wird immer mit diesen Funktionen neu bewertet, nie der LP-Zielwert gelesen (er enthält bei Gleichstandsauflösung ein Zusatzglied).
Konvention: Kosten werden minimiert; alpha ist das Konfidenzniveau, der Tail ist die teuerste (1 − alpha)-Masse (wie in `cvar-demo`)."""

import numpy as np


def cvar_diskret(werte, gewichte, alpha) -> float:
    """CVaR_alpha einer diskreten Verteilung: Mittel der oberen (1 − alpha)-Masse; ein Atom am Rand zählt anteilig (Rockafellar/Uryasev)."""
    werte = np.asarray(werte, float)
    gewichte = np.asarray(gewichte, float)
    o = np.argsort(-werte, kind="stable")
    tail = 1.0 - alpha
    rest = tail
    summe = 0.0
    for v, p in zip(werte[o], gewichte[o]):
        nimm = min(p, rest)
        summe += nimm * v
        rest -= nimm
        if rest <= 1e-15:
            break
    return summe / tail


def bewerte_politik(inst, tr, x, y0, p0, t0=0, s0=0.0):
    """Bestand am Ende jedes Knotens `ye`, Knotenkosten `inc` (Lager h·Bestand⁺ + Fehlmenge b·Rückstand) und Pfadkosten bis zum Knoten `w`
    (inklusive Bestellkosten der Vorfahren) für die Entscheidungen x je Knoten (Entscheidung am Knoten vor der Nachfrage seiner Kinder).
    Lieferverzug 0: die Bestellung des Elternknotens trifft vor der Nachfrage ein; Lieferverzug 1: erst die Bestellung des Großelternknotens (Wurzel: p0)."""
    ye = np.zeros(tr.n)
    inc = np.zeros(tr.n)
    w = np.zeros(tr.n)
    ye[0] = y0
    w[0] = s0
    for n in range(1, tr.n):
        q = tr.parent[n]
        if inst.L == 0:
            ankunft = x[q]
        else:
            ankunft = p0 if q == 0 else x[tr.parent[q]]
        s = tr.depth[n]
        ye[n] = ye[q] + ankunft - tr.dem[n]
        inc[n] = inst.h[t0 + s - 1] * max(ye[n], 0) + inst.b[t0 + s - 1] * max(-ye[n], 0)
        w[n] = w[q] + inst.c[t0 + tr.depth[q]] * x[q] + inc[n]
    return ye, inc, w


def kriterium(inst, tr, x, y0, p0, krit, alpha, t0=0) -> float:
    """Wert einer Politik x im Kriterium `krit`: "pfad" (CVaR der Pfadkosten), "mittel", "max" (größte Pfadkosten) oder "verschachtelt"
    (Knotenwert = Kosten des Knotens + CVaR über die Kinder, rekursiv)."""
    _, inc, w = bewerte_politik(inst, tr, x, y0, p0, t0)
    blaetter = np.where(tr.depth == tr.R)[0]
    if krit == "pfad":
        return cvar_diskret(w[blaetter], tr.prob[blaetter], alpha)
    if krit == "mittel":
        return float(np.dot(tr.prob[blaetter], w[blaetter]))
    if krit == "max":
        return float(w[blaetter].max())
    if krit == "verschachtelt":
        V = np.zeros(tr.n)
        for n in range(tr.n - 1, -1, -1):
            if tr.depth[n] == tr.R:
                V[n] = inc[n]
            else:
                kinder = tr.ch[n]
                V[n] = inc[n] + inst.c[t0 + tr.depth[n]] * x[n] + cvar_diskret(V[kinder], tr.prob[kinder] / tr.prob[n], alpha)
        return float(V[0])
    raise ValueError(f"unbekanntes Kriterium {krit!r}")
