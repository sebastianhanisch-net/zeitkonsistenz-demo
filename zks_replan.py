"""Neuplanung nach jeder Beobachtung: Teilbaum-Neuplanung (TN) und Schwellen-Neuplanung (SN), dazu die Kontrollen (Erwartungswert, Worst-Fall, verschachtelt).

Wer an jedem Knoten die Restaufgabe (den Teilbaum) neu löst und nur deren erste Entscheidung umsetzt, fährt eine Politik. Die Wurzelentscheidung stammt aus dem Plan.
 • TN: dasselbe Kriterium auf der bedingten Verteilung der Restkosten ("pfad"; der Teilbaum bekommt die bisherigen Kosten s0 als versunkenen Betrag).
 • SN: die Restaufgabe mit festgehaltener Schwelle η* und den bisherigen Pfadkosten ("feste_schwelle"): ein Erwartungswertproblem in (Knoten, bisherige Kosten).
   Sie wendet NICHT dasselbe Kriterium auf die Restaufgabe an, sondern führt η* als Zusatzzustand mit; per Konstruktion bleibt sie beim Plan (Rockafellar/Uryasev).
 • Neuplanung zweistufig (NZ) steckt nicht in dieser Datei: der Name steht in den Schwesterdemos für ein anderes Verfahren (die `rolling-horizon-demo` bestellt aus dem bedingten Quantil, ohne CVaR) und wird hier nicht gemessen."""

import numpy as np

from zks_criteria import bewerte_politik, kriterium
from zks_scenario import teilbaum
from zks_solve import loese


def neuplanung(inst, tr, x_plan, krit, alpha, zweites_ziel, eta=None):
    """Politik der Neuplanung im Kriterium `krit` ("pfad" = TN, "feste_schwelle" = SN, "mittel", "max", "verschachtelt" = Kontrollen)."""
    xr = np.full(tr.n, np.nan)
    xr[0] = x_plan[0]
    ye = np.zeros(tr.n)
    w = np.zeros(tr.n)
    ye[0] = inst.y0
    for k in range(1, tr.n):
        q = tr.parent[k]
        if inst.L == 0:
            ankunft = xr[q]
        else:
            ankunft = inst.p0 if q == 0 else xr[tr.parent[q]]
        s = tr.depth[k]
        ye[k] = ye[q] + ankunft - tr.dem[k]
        inc = inst.h[s - 1] * max(ye[k], 0) + inst.b[s - 1] * max(-ye[k], 0)
        w[k] = w[q] + inst.c[tr.depth[q]] * xr[q] + inc
        if s < tr.R:
            sub = teilbaum(tr, k)
            unterwegs = xr[q] if inst.L == 1 else 0.0
            xs, _ = loese(inst, sub, ye[k], unterwegs, krit, alpha, t0=int(s), zweites_ziel=zweites_ziel, eta=eta, s0=w[k])
            xr[k] = xs[0]
    return xr


def relative_luecke(inst, tr, x_plan, x_politik, krit, alpha) -> float:
    """(J(Politik) − J(Plan)) / J(Plan), immer im Kriterium der Wurzel gemessen (bei Pfad-CVaR: dem Wurzelkriterium)."""
    j_plan = kriterium(inst, tr, x_plan, inst.y0, inst.p0, krit, alpha)
    j_pol = kriterium(inst, tr, x_politik, inst.y0, inst.p0, krit, alpha)
    return (j_pol - j_plan) / abs(j_plan)


def pfadkosten_der_politik(inst, tr, x):
    """Kosten jedes Blatts (Pfades) der Politik und ihre Wahrscheinlichkeiten."""
    _, _, w = bewerte_politik(inst, tr, x, inst.y0, inst.p0)
    blaetter = np.where(tr.depth == tr.R)[0]
    return w[blaetter], tr.prob[blaetter]
