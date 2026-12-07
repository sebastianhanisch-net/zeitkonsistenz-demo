"""Orakel-Tests zeitkonsistenz-demo: andere Rechenwege als der LP-Kern der Demo (`zks_solve`, `highspy` direkt).

1. Handrechnung in Brüchen und Aufzählung aller 35 937 Gitterpläne: `tests/test_hand.py` (Winzbeispiel, alle Plan-Werte, TN, SN, verschachtelt).
2. Einstufiger Baum (T = 1): das Optimum ist eine Funktion einer einzigen Variablen; `scipy.optimize.minimize_scalar` auf der reinen Python-Bewertung `kriterium`
   (kein LP) liefert dasselbe Optimum wie der LP-Kern, für Pfad-CVaR, Erwartungswert und Worst-Fall.
3. Zweistufiger Baum: ein von Grund auf anders aufgebautes LP (dichte Matrizen, Pfadkosten als lineare Formen der Entscheidungen, `scipy.optimize.linprog`)
   liefert denselben Pfad-CVaR-Optimalwert wie der LP-Kern, für Lieferverzug 0 und 1.
4. Verschachteltes CVaR: Rückwärtsrechnung über die Entscheidungen eines kleinen Gitters (T = 2 mit einer Entscheidung je Ebene, Gitterpläne aufgezählt)
   gegen den LP-Kern.
5. Ein CVaR-Gleichstand: zwei Gleichstandsauflösungen mit verschiedenen Plänen und gleichem Optimalwert."""

import itertools

import numpy as np
import pytest

import zks_constants as C
import zks_criteria as K
import zks_evaluation as E
import zks_scenario as S
import zks_solve as SV

sp = pytest.importorskip("scipy.optimize")


# ------------------------------------------------------------------------------------------------------------------------------ T = 1: eine Variable
def _einstufig(seed, **kw):
    inst = S.erzeuge_instanz(seed, T=1, L=0, rho=0.0, **kw)
    return inst, S.baue_baum(inst)


@pytest.mark.parametrize("seed", range(1, 16))
@pytest.mark.parametrize("krit", ["pfad", "mittel", "max"])
def test_einstufig_lp_kern_gleich_skalare_minimierung(seed, krit):
    inst, tr = _einstufig(seed, cv=0.3)
    alpha = 0.75

    def j(x):
        return K.kriterium(inst, tr, np.array([x, np.nan, np.nan, np.nan]), inst.y0, inst.p0, krit, alpha)

    # das Kriterium ist stückweise linear und konvex in x: Zerlegung in Intervalle zwischen den Knickstellen, auf jedem Intervall beschränkte Minimierung
    knicke = sorted({0.0, inst.U} | {min(max(d - inst.y0, 0.0), inst.U) for d in tr.dem[1:]})
    best = min(sp.minimize_scalar(j, bounds=(a, b), method="bounded", options={"xatol": 1e-12}).fun for a, b in zip(knicke, knicke[1:]) if b > a)
    x, _ = SV.loese(inst, tr, inst.y0, inst.p0, krit, alpha)
    assert j(x[0]) == pytest.approx(best, abs=1e-6)


# ------------------------------------------------------------------------------------------------------------------------------ T = 2: LP mit dichten Matrizen
def _pfad_cvar_optimum_scipy(inst, tr, alpha):
    """Pfad-CVaR-Optimum: Variablen x_k (Knoten mit Kindern), dann η und z_l je Blatt. Pfadkosten als lineare Formen, die Nachfrage fließt als Konstante ein.

    Die Kosten je Knoten sind konvex-stückweise-linear im Bestand; sie werden mit zwei Hilfsvariablen je Knoten (o_k, u_k) ≥ 0 und o − u = Bestand ausgedrückt
    (Minimierung drückt jeweils eine auf null: Kosten h·o + b·u)."""
    n = tr.n
    inner = [k for k in range(n) if tr.depth[k] < tr.R]
    xi = {k: i for i, k in enumerate(inner)}
    non_root = list(range(1, n))
    oi = {k: len(inner) + i for i, k in enumerate(non_root)}
    ui = {k: len(inner) + len(non_root) + i for i, k in enumerate(non_root)}
    leaves = [k for k in range(n) if tr.depth[k] == tr.R]
    nv0 = len(inner) + 2 * len(non_root)
    eta = nv0
    zi = {l: nv0 + 1 + i for i, l in enumerate(leaves)}
    nv = nv0 + 1 + len(leaves)

    # lineare Form des Bestands je Knoten: (Vektor über x, Konstante)
    bestand = {0: (np.zeros(nv), inst.y0)}
    for k in non_root:
        q = tr.parent[k]
        v, c = bestand[q][0].copy(), bestand[q][1] - tr.dem[k]
        if inst.L == 0:
            v[xi[q]] += 1.0
        elif q == 0:
            c += inst.p0
        else:
            v[xi[tr.parent[q]]] += 1.0
        bestand[k] = (v, c)
    a_eq, b_eq = [], []
    for k in non_root:
        row = bestand[k][0].copy()
        row[oi[k]] -= 1.0
        row[ui[k]] += 1.0
        a_eq.append(row)
        b_eq.append(-bestand[k][1])
    # Pfadkosten als Form: Summe über die Vorfahren
    a_ub, b_ub = [], []
    for l in leaves:
        form = np.zeros(nv)
        k = l
        while k != 0:
            s = tr.depth[k]
            form[oi[k]] += inst.h[s - 1]
            form[ui[k]] += inst.b[s - 1]
            q = tr.parent[k]
            form[xi[q]] += inst.c[tr.depth[q]]
            k = q
        form[eta] -= 1.0
        form[zi[l]] -= 1.0
        a_ub.append(form)
        b_ub.append(0.0)
    cost = np.zeros(nv)
    cost[eta] = 1.0
    for l in leaves:
        cost[zi[l]] = tr.prob[l] / (1 - alpha)
    bounds = [(0, inst.U)] * len(inner) + [(0, None)] * (2 * len(non_root)) + [(None, None)] + [(0, None)] * len(leaves)
    res = sp.linprog(cost, A_ub=np.array(a_ub), b_ub=b_ub, A_eq=np.array(a_eq), b_eq=b_eq, bounds=bounds, method="highs")
    assert res.status == 0
    return res.fun


@pytest.mark.parametrize("L", [0, 1])
@pytest.mark.parametrize("alpha", [0.5, 0.8, 0.95])
@pytest.mark.parametrize("seed", range(1, 7))
def test_zweistufig_lp_kern_gleich_unabhaengiges_scipy_lp(seed, alpha, L):
    inst = S.erzeuge_instanz(seed, T=2, L=L, rho=0.5, cv=0.3)
    tr = S.baue_baum(inst)
    x, _ = SV.loese(inst, tr, inst.y0, inst.p0, "pfad", alpha)
    assert K.kriterium(inst, tr, x, inst.y0, inst.p0, "pfad", alpha) == pytest.approx(_pfad_cvar_optimum_scipy(inst, tr, alpha), rel=1e-7)


def test_scipy_orakel_stimmt_im_winzbeispiel_mit_der_handrechnung():
    inst, tr = S.winzbeispiel(3.0, 0.5)
    assert _pfad_cvar_optimum_scipy(inst, tr, 0.5) == pytest.approx(23 / 16, abs=1e-9)


# ------------------------------------------------------------------------------------------------------------------------------ verschachtelt: Aufzählung
def test_verschachteltes_optimum_gleich_gitteraufzaehlung_im_zweistufigen_baum():
    """T = 2 mit Q = 2 und dem Gitter 0, 1/4, …, 2 für alle drei Entscheidungen: das Optimum des LP-Kerns liegt nie über dem besten Gitterplan
    und höchstens so weit darunter, wie das Gitter es hergibt (das Winzbeispiel liegt auf dem Gitter und trifft das Optimum 24/16 genau)."""
    inst, tr = S.winzbeispiel(3.0, 0.5)
    gitter = np.arange(0, 2.0001, 0.25)
    beste = min(K.kriterium(inst, tr, np.array([a, b, c] + [np.nan] * 4), 0.0, 0.0, "verschachtelt", 0.5) for a, b, c in itertools.product(gitter, repeat=3))
    x, _ = SV.loese(inst, tr, 0.0, 0.0, "verschachtelt", 0.5)
    lp = K.kriterium(inst, tr, x, 0.0, 0.0, "verschachtelt", 0.5)
    assert lp == pytest.approx(24 / 16, abs=1e-9) and lp <= beste + 1e-12 and beste == pytest.approx(24 / 16, abs=1e-9)


@pytest.mark.parametrize("seed", range(1, 6))
def test_verschachtelt_lp_kern_nie_schlechter_als_zufallspolitiken(seed):
    inst = S.erzeuge_instanz(seed, T=2, L=0, rho=0.5, cv=0.3)
    tr = S.baue_baum(inst)
    x, _ = SV.loese(inst, tr, inst.y0, inst.p0, "verschachtelt", 0.8)
    j = K.kriterium(inst, tr, x, inst.y0, inst.p0, "verschachtelt", 0.8)
    rng = np.random.default_rng(seed)
    for _ in range(200):
        xr = np.where(tr.depth < tr.R, rng.uniform(0, inst.U, tr.n), np.nan)
        assert K.kriterium(inst, tr, xr, inst.y0, inst.p0, "verschachtelt", 0.8) >= j - 1e-8


# ------------------------------------------------------------------------------------------------------------------------------ Gleichstand
def test_gleichstand_zwei_aufloesungen_verschiedene_plaene_gleicher_optimalwert():
    """Es gibt Instanzen, in denen die beiden Gleichstandsauflösungen verschiedene Pläne mit demselben Pfad-CVaR liefern; die Lücke ist dann gleich."""
    gefunden = 0
    for seed in range(1001, 1031):
        inst = S.erzeuge_instanz(seed)
        tr = S.baue_baum(inst)
        p = E.messe_pfad(inst, tr, 0.9)
        if p["pd"] > 1e-6:
            gefunden += 1
            assert p["opt_diff"] < 1e-8 and abs(p["g"][0] - p["g"][1]) < C.TOL_LUECKE
    assert gefunden >= 1
