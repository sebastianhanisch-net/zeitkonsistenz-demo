"""Die mehrstufige Aufgabe als LP: Entscheidung je Knoten (stetig, 0 ≤ x ≤ Q), Bestandsgleichungen mit Rückstand, ein Kriterium als Ziel.

Jede Regel ist eine eigene Funktion mit expliziten Ein- und Ausgaben (DEMO-PLAYBOOK §1b): `_entscheidungen`, `_bestandsgleichungen`, `_zweites_ziel`,
`_pfadkosten`, `_ziel_*`; `loese` ruft nur der Reihe nach auf. Der Baum kann auch ein Teilbaum sein (Neuplanung): dann ist `t0` die Stufe seiner Wurzel,
`y0` der Bestand dort, `p0` die unterwegs befindliche Bestellung (Lieferverzug 1) und `s0` die bisherigen Pfadkosten."""

import numpy as np

from zks_lp import INF, LPBaukasten


def _entscheidungen(b: LPBaukasten, inst, tr):
    """Spalte x je Knoten mit Kindern (stetig von 0 bis Q); -1 an den Blättern."""
    xid = -np.ones(tr.n, dtype=int)
    for k in range(tr.n):
        if tr.depth[k] < tr.R:
            xid[k] = b.col(0.0, inst.U, 0.0)
    return xid


def _bestandsgleichungen(b: LPBaukasten, inst, tr, xid, y0, p0, t0):
    """Je Knoten k > 0: Bestand = Bestand des Elternknotens + Ankunft − Nachfrage, getrennt in Überbestand yp und Rückstand ym (beide ≥ 0)."""
    n = tr.n
    yp = [None] * n
    ym = [None] * n
    for k in range(1, n):
        q = tr.parent[k]
        yp[k] = b.col(0.0, INF, 0.0)
        ym[k] = b.col(0.0, INF, 0.0)
        koef = {yp[k]: 1.0, ym[k]: -1.0}
        rhs = -tr.dem[k]
        if q == 0:
            rhs += y0
        else:
            koef[yp[q]] = koef.get(yp[q], 0.0) - 1.0
            koef[ym[q]] = koef.get(ym[q], 0.0) + 1.0
        if inst.L == 0:
            koef[xid[q]] = koef.get(xid[q], 0.0) - 1.0
        elif q == 0:
            rhs += p0
        else:
            g = tr.parent[q]
            koef[xid[g]] = koef.get(xid[g], 0.0) - 1.0
        b.row(koef, rhs, rhs)
    return yp, ym


def _zweites_ziel(b: LPBaukasten, inst, tr, xid, yp, ym, gewicht, t0):
    """Gleichstandsauflösung: erwartete Kosten mit kleinem Gewicht (+ oder −) als zweites Ziel. Der Plan wird danach neu bewertet."""
    if gewicht == 0.0:
        return
    for k in range(tr.n):
        if xid[k] >= 0:
            b.cost[xid[k]] += gewicht * tr.prob[k] * inst.c[t0 + tr.depth[k]]
    for k in range(1, tr.n):
        s = tr.depth[k]
        b.cost[yp[k]] += gewicht * tr.prob[k] * inst.h[t0 + s - 1]
        b.cost[ym[k]] += gewicht * tr.prob[k] * inst.b[t0 + s - 1]


def _pfadkosten(b: LPBaukasten, inst, tr, xid, yp, ym, s0, t0):
    """Pfadkosten w je Knoten: w = w(Eltern) + Bestellkosten des Elternknotens + Lager- und Fehlmengenkosten des Knotens; w(Wurzel) = s0."""
    wid = [b.col(-INF, INF, 0.0) for _ in range(tr.n)]
    b.row({wid[0]: 1.0}, s0, s0)
    for k in range(1, tr.n):
        q = tr.parent[k]
        s = tr.depth[k]
        b.row({wid[k]: 1.0, wid[q]: -1.0, xid[q]: -inst.c[t0 + tr.depth[q]], yp[k]: -inst.h[t0 + s - 1], ym[k]: -inst.b[t0 + s - 1]}, 0.0, 0.0)
    return wid


def _ziel_pfad_cvar(b: LPBaukasten, tr, wid, alpha, eta=None):
    """Pfad-CVaR (Rockafellar/Uryasev): min η + E[(W − η)⁺]/(1 − α). Mit festem `eta` entfällt die Spalte η: die Schwelle ist festgehalten
    (Zielfunktion E[(W − η)⁺]/(1 − α), ein Erwartungswertproblem). Rückgabe: die Spalte von η oder None."""
    blaetter = np.where(tr.depth == tr.R)[0]
    eta_spalte = None
    if eta is None:
        eta_spalte = b.col(-INF, INF, 1.0)
    for l in blaetter:
        u = b.col(0.0, INF, tr.prob[l] / (1 - alpha))
        koef = {wid[l]: 1.0, u: -1.0}
        if eta is None:
            koef[eta_spalte] = -1.0
            b.row(koef, -INF, 0.0)
        else:
            b.row(koef, -INF, eta)
    return eta_spalte


def _ziel_mittel(b: LPBaukasten, tr, wid):
    for l in np.where(tr.depth == tr.R)[0]:
        b.cost[wid[l]] += tr.prob[l]


def _ziel_max(b: LPBaukasten, tr, wid):
    z = b.col(-INF, INF, 1.0)
    for l in np.where(tr.depth == tr.R)[0]:
        b.row({wid[l]: 1.0, z: -1.0}, -INF, 0.0)


def _ziel_verschachtelt(b: LPBaukasten, inst, tr, xid, yp, ym, alpha, t0):
    """Verschachteltes CVaR: Knotenwert V_k = Kosten des Knotens + Bestellkosten + CVaR_α der Kinderwerte (je Knoten ein Rockafellar/Uryasev-LP)."""
    V = [b.col(-INF, INF, 0.0) for _ in range(tr.n)]
    b.cost[V[0]] += 1.0
    for k in range(tr.n):
        koef = {V[k]: 1.0}
        if k > 0:
            s = tr.depth[k]
            koef[yp[k]] = -inst.h[t0 + s - 1]
            koef[ym[k]] = -inst.b[t0 + s - 1]
        if tr.depth[k] < tr.R:
            koef[xid[k]] = -inst.c[t0 + tr.depth[k]]
            e = b.col(-INF, INF, 0.0)
            koef[e] = -1.0
            for c_ in tr.ch[k]:
                u = b.col(0.0, INF, 0.0)
                koef[u] = -(tr.prob[c_] / tr.prob[k]) / (1 - alpha)
                b.row({V[c_]: 1.0, e: -1.0, u: -1.0}, -INF, 0.0)
        b.row(koef, 0.0, 0.0)


def loese(inst, tr, y0, p0, krit, alpha, t0=0, zweites_ziel=0.0, eta=None, s0=0.0):
    """Minimiert das Kriterium `krit` ("pfad", "mittel", "max", "verschachtelt" oder "feste_schwelle" mit der Schwelle `eta`) über die nichtantizipative
    Entscheidung x (je Knoten mit Kindern). Rückgabe: (x je Knoten, nan an Blättern; η des LP oder None)."""
    b = LPBaukasten()
    xid = _entscheidungen(b, inst, tr)
    yp, ym = _bestandsgleichungen(b, inst, tr, xid, y0, p0, t0)
    _zweites_ziel(b, inst, tr, xid, yp, ym, zweites_ziel, t0)
    eta_spalte = None
    if krit == "verschachtelt":
        _ziel_verschachtelt(b, inst, tr, xid, yp, ym, alpha, t0)
    elif krit in ("pfad", "mittel", "max", "feste_schwelle"):
        wid = _pfadkosten(b, inst, tr, xid, yp, ym, s0, t0)
        if krit == "pfad":
            eta_spalte = _ziel_pfad_cvar(b, tr, wid, alpha)
        elif krit == "feste_schwelle":
            _ziel_pfad_cvar(b, tr, wid, alpha, eta=eta)
        elif krit == "mittel":
            _ziel_mittel(b, tr, wid)
        else:
            _ziel_max(b, tr, wid)
    else:
        raise ValueError(f"unbekanntes Kriterium {krit!r}")
    sol, _ = b.solve()
    x = np.full(tr.n, np.nan)
    for k in range(tr.n):
        if xid[k] >= 0:
            x[k] = sol[xid[k]]
    return x, (float(sol[eta_spalte]) if eta_spalte is not None else None)
