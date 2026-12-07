"""Das Winzbeispiel von Hand: alles in Brüchen (Einheiten 1/16), Aufzählung aller 35 937 Gitterpläne, danach dieselben Werte aus dem LP-Kern.

Winzbeispiel: T = 2, Lieferverzug 0, Anfangsbestand 0, Bestellkosten 0, Q = 2, h = 1, b = 3, Nachfrage je Stufe 0 oder 1 mit je 1/2, α = 1/2.
Mengen in Einheiten von 1/16 (x von 0 bis 32, Nachfrage 0 oder 16), Kosten ebenfalls in 1/16. Die Handrechnung nutzt weder zks_*-Code noch ein LP."""

import itertools
import math
from fractions import Fraction as Fr

import numpy as np
import pytest

import zks_constants as C
import zks_evaluation as E

E16 = 16
H, B = 1, 3
U = 2 * E16


def inc(y):
    """Kosten einer Periode bei Bestand y (in 1/16)."""
    return H * y if y >= 0 else -B * y


def blattkosten(x1, a, g):
    """Pfadkosten (in 1/16) der Pfade (0,0), (0,1), (1,0), (1,1); a = x₂ nach d₁ = 0, g = x₂ nach d₁ = 1."""
    out = []
    for d1 in (0, E16):
        y1 = x1 - d1
        x2 = a if d1 == 0 else g
        for d2 in (0, E16):
            out.append(inc(y1) + inc(y1 + x2 - d2))
    return out


def cvar_haelfte(kosten):
    s = sorted(kosten, reverse=True)
    return Fr(s[0] + s[1], 2)


def cvar_exakt(werte, gewichte, alpha):
    """CVaR_α einer diskreten Verteilung in Brüchen: Mittel der oberen (1 − α)-Masse, Atome am Rand anteilig."""
    rest = 1 - alpha
    summe = Fr(0)
    for v, p in sorted(zip(werte, gewichte), key=lambda t: -t[0]):
        nimm = min(p, rest)
        summe += nimm * v
        rest -= nimm
        if rest == 0:
            break
    return summe / (1 - alpha)


PLAN = (15, 1, 13)
ALLE = {p: cvar_haelfte(blattkosten(*p)) for p in itertools.product(range(U + 1), repeat=3)}


def test_pfadkosten_und_pfad_cvar_des_plans_von_hand():
    k = blattkosten(*PLAN)
    assert k == [31, 15, 15, 15]
    assert sum(Fr(1, 4) * c for c in k) == Fr(19)                      # erwartete Kosten 19/16
    assert cvar_haelfte(k) == 23 and cvar_exakt(k, [Fr(1, 4)] * 4, Fr(1, 2)) == 23   # 23/16
    assert inc(15) + inc(15 + 1 - 0) == 31 and inc(15) + inc(15 + 1 - 16) == 15       # Zweig d₁ = 0
    assert inc(15 - 16) + inc(15 - 16 + 13 - 0) == 15 and inc(15 - 16) + inc(15 - 16 + 13 - 16) == 15   # Zweig d₁ = 1


def test_aufzaehlung_aller_gitterplaene_das_optimum_ist_eindeutig():
    assert len(ALLE) == 33 ** 3 == 35937
    opt = min(ALLE.values())
    optimale = [p for p, v in ALLE.items() if v == opt]
    assert opt == 23 and optimale == [PLAN]


def test_teilbaum_neuplanung_nach_d1_gleich_0_waehlt_null():
    def bedingt(x1, x2):
        return cvar_exakt([inc(x1 + x2 - d2) for d2 in (0, E16)], [Fr(1, 2)] * 2, Fr(1, 2))
    assert bedingt(15, 1) == 16 and bedingt(15, 0) == 15                       # 16/16 gegen 15/16
    w = {x2: bedingt(15, x2) for x2 in range(U + 1)}
    assert [x2 for x2, v in w.items() if v == min(w.values())] == [0]
    w1 = {x2: cvar_exakt([inc(15 - E16 + x2 - d2) for d2 in (0, E16)], [Fr(1, 2)] * 2, Fr(1, 2)) for x2 in range(U + 1)}
    assert [x2 for x2, v in w1.items() if v == min(w1.values())] == [13]       # nach d₁ = 1 wie der Plan
    k = blattkosten(15, 0, 13)
    assert k == [30, 18, 15, 15] and cvar_haelfte(k) == 24
    assert Fr(24 - 23, 23) == Fr(1, 23) and abs(float(Fr(1, 23)) - 0.043478) < 1e-6


def test_verschachteltes_cvar_ist_hier_das_maximum_und_optimal_bei_3_4_0_1():
    def verschachtelt(x1, a, g):
        zweige = []
        for d1 in (0, E16):
            y1 = x1 - d1
            x2 = a if d1 == 0 else g
            zweige.append(inc(y1) + cvar_exakt([inc(y1 + x2 - d2) for d2 in (0, E16)], [Fr(1, 2)] * 2, Fr(1, 2)))
        return cvar_exakt(zweige, [Fr(1, 2)] * 2, Fr(1, 2))
    alle_n = {p: verschachtelt(*p) for p in itertools.product(range(U + 1), repeat=3)}
    opt_n = min(alle_n.values())
    assert opt_n == 24 and alle_n[(12, 0, 16)] == 24
    assert all(verschachtelt(*p) == max(blattkosten(*p)) for p in [(12, 0, 16), PLAN, (15, 0, 13), (0, 0, 0)])
    assert opt_n == min(max(blattkosten(*p)) for p in ALLE)                   # gleich dem Worst-Fall-Optimum
    kn = blattkosten(12, 0, 16)
    assert kn == [24, 24, 24, 24] and cvar_haelfte(kn) - 23 == 1               # Pfad-CVaR des verschachtelten Plans 24/16
    assert sum(Fr(1, 4) * c for c in kn) == 24 > 19                            # erwartete Kosten 24/16 gegen 19/16
    assert verschachtelt(*PLAN) == 31 != cvar_haelfte(blattkosten(*PLAN))      # derselbe Plan, zwei Kriterien: 31/16 gegen 23/16


def test_schwelle_eta_des_plans_ist_15_16_und_der_plan_minimiert_den_erwartungswert_ueber_der_schwelle():
    k = blattkosten(*PLAN)

    def ru(kosten, eta):
        return eta + sum(Fr(1, 4) * max(c - eta, 0) for c in kosten) / Fr(1, 2)
    etas = [Fr(e) for e in range(40)]
    assert min(etas, key=lambda e: ru(k, e)) == 15 and ru(k, 15) == 23 and [e for e in etas if ru(k, e) == 23] == [15]
    ew = {p: sum(Fr(1, 4) * max(c - 15, 0) for c in blattkosten(*p)) for p in ALLE}
    assert ew[PLAN] == min(ew.values()) == 4
    ew_d0 = {x2: sum(Fr(1, 2) * max(15 + inc(15 + x2 - d2) - 15, 0) for d2 in (0, E16)) for x2 in range(U + 1)}
    assert [x2 for x2, v in ew_d0.items() if v == min(ew_d0.values())] == [1]   # SN nach d₁ = 0 (versunken 15/16 = η): 1/16 wie der Plan


def test_cvar_grenzfaelle_in_bruechen():
    v3 = [Fr(1), Fr(2), Fr(10)]
    p3 = [Fr(1, 2), Fr(3, 8), Fr(1, 8)]
    assert cvar_exakt(v3, p3, Fr(0)) == sum(v * p for v, p in zip(v3, p3))     # α = 0: Erwartungswert
    assert cvar_exakt(v3, p3, 1 - Fr(1, 100)) == 10 == cvar_exakt(v3, p3, 1 - Fr(1, 8))   # Tail höchstens so groß wie die Masse des Maximums
    assert cvar_exakt(v3, p3, 1 - Fr(1, 4)) == 6                                # (1/8 · 10 + 1/8 · 2) / (1/4)


def test_der_lp_kern_liefert_dieselben_werte_wie_die_handrechnung():
    a = E.analysiere_winzbeispiel(0.5, 3, 0.5)
    assert np.allclose(a["x_plan"] * 16, [15, 1, 13], atol=1e-6)
    assert np.allclose(a["x_tn"] * 16, [15, 0, 13], atol=1e-6)
    assert np.allclose(a["x_sn"] * 16, [15, 1, 13], atol=1e-6)
    assert np.allclose(a["x_nested"] * 16, [12, 0, 16], atol=1e-6)
    assert a["j_plan"] * 16 == pytest.approx(23, abs=1e-9) and a["j_tn"] * 16 == pytest.approx(24, abs=1e-9)
    assert a["j_sn"] * 16 == pytest.approx(23, abs=1e-9) and a["j_nested_opt"] * 16 == pytest.approx(24, abs=1e-9)
    assert a["j_nested_in_pfad"] * 16 == pytest.approx(24, abs=1e-9)
    assert a["eta"] * 16 == pytest.approx(15, abs=1e-6)
    assert np.allclose(a["k_plan"] * 16, [31, 15, 15, 15]) and np.allclose(a["k_tn"] * 16, [30, 18, 15, 15])
    assert min(a["g"]) == pytest.approx(1 / 23, abs=1e-9) and a["urteil"] == "luecke"
    assert max(a["sn_g"]) < 1e-9
    assert a["mean_plan"] * 16 == pytest.approx(19) and a["mean_tn"] * 16 == pytest.approx(19.5)


def test_entropisches_mass_ist_statisch_gleich_verschachtelt_der_cvar_nicht():
    """Turmeigenschaft des Exponentialnutzens (entropisches Maß) am Winzbeispiel, für vier Pläne und drei γ."""
    def entropisch(werte, gewichte, gamma):
        return math.log(sum(g * math.exp(gamma * w) for w, g in zip(werte, gewichte))) / gamma
    for p in [PLAN, (15, 0, 13), (12, 0, 16), (3, 29, 7)]:
        for gamma in (0.1, 1.0, 3.0):
            stat = entropisch([c / 16 for c in blattkosten(*p)], [0.25] * 4, gamma)
            zweige = []
            for d1 in (0, E16):
                y1 = p[0] - d1
                x2 = p[1] if d1 == 0 else p[2]
                zweige.append(inc(y1) / 16 + entropisch([inc(y1 + x2 - d2) / 16 for d2 in (0, E16)], [0.5, 0.5], gamma))
            assert abs(stat - entropisch(zweige, [0.5, 0.5], gamma)) < 1e-12
    assert C.TOL_LUECKE > 0
