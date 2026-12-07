"""Neuplanung: Eigenschaften (Kontrollen ohne Lücke, SN ohne Lücke, Plan optimal, Lücke nie negativ) und Randfälle der Politik-Konstruktion."""

import numpy as np
import pytest

import zks_constants as C
import zks_criteria as K
import zks_evaluation as E
import zks_replan as RP
import zks_scenario as S
import zks_solve as SV


@pytest.fixture(scope="module")
def klein():
    """Drei Instanzen mit T = 3 (Lieferverzug 0 und 1, mit und ohne Persistenz)."""
    out = []
    for seed, L, rho in ((1007, 0, 0.5), (1008, 1, 0.0), (1011, 0, 0.0)):
        inst = S.erzeuge_instanz(seed, T=3, L=L, rho=rho, cv=0.3)
        out.append((inst, S.baue_baum(inst, 0)))
    return out


def test_die_erste_entscheidung_der_neuplanung_ist_die_des_plans(zufall3):
    inst, tr = zufall3
    x, _ = SV.loese(inst, tr, inst.y0, inst.p0, "pfad", 0.9)
    xr = RP.neuplanung(inst, tr, x, "pfad", 0.9, C.ZWEITES_ZIEL)
    assert xr[0] == x[0] and np.isnan(xr[tr.depth == tr.R]).all() and np.isfinite(xr[tr.depth < tr.R]).all()


def test_luecke_ist_nie_negativ_denn_der_plan_ist_im_wurzelkriterium_optimal(klein):
    for inst, tr in klein:
        for a in C.ALPHAS_RASTER:
            p = E.messe_pfad(inst, tr, a)
            assert min(p["g"]) >= -1e-9
            # der Plan ist optimal: keine zufällige zulässige Politik ist besser
            rng = np.random.default_rng(1)
            for _ in range(20):
                x = np.where(tr.depth < tr.R, rng.uniform(0, inst.U, tr.n), np.nan)
                assert K.kriterium(inst, tr, x, inst.y0, inst.p0, "pfad", a) >= p["opt"] - 1e-9


def test_kontrollen_erwartungswert_und_worst_fall_haben_keine_luecke(klein):
    """Erwartungswert und Worst-Fall sind im Vehikel dieser Demo zeitkonsistent: die Neuplanung im eigenen Kriterium verliert nichts."""
    for inst, tr in klein:
        k = E.messe_kontrollen(inst, tr)
        assert max(max(k["mittel"]), max(k["max"])) < 1e-8


def test_schwellen_neuplanung_bleibt_beim_plan_im_wurzelkriterium(klein):
    for inst, tr in klein:
        for a in C.ALPHAS_RASTER:
            p = E.messe_pfad(inst, tr, a, mit_sn=True)
            assert max(p["sn"]) < 1e-8


def test_verschachtelter_plan_hat_keine_luecke_in_seinem_eigenen_kriterium(klein):
    for inst, tr in klein:
        a = 0.8
        p = E.messe_pfad(inst, tr, a)
        v = E.messe_verschachtelt(inst, tr, a, p)
        assert v["ngap"] < 1e-8 and v["nopt"] > 0


def test_ein_stufiger_baum_hat_keine_luecke_und_beide_cvar_stimmen_ueberein():
    for seed in (1001, 1002, 1003):
        inst = S.erzeuge_instanz(seed, T=1, L=0, rho=0.0, cv=0.3)
        tr = S.baue_baum(inst)
        p = E.messe_pfad(inst, tr, 0.9)
        v = E.messe_verschachtelt(inst, tr, 0.9, p)
        assert max(p["g"]) < 1e-9 and v["nopt"] == pytest.approx(p["opt"], rel=1e-7)


def test_relative_luecke_ist_der_abstand_im_kriterium_des_plans(winz):
    inst, tr = winz
    x = np.array([15 / 16, 1 / 16, 13 / 16] + [np.nan] * 4)
    xr = np.array([15 / 16, 0.0, 13 / 16] + [np.nan] * 4)
    assert RP.relative_luecke(inst, tr, x, xr, "pfad", 0.5) == pytest.approx(1 / 23)
    assert RP.relative_luecke(inst, tr, x, x, "pfad", 0.5) == 0.0


def test_pfadkosten_der_politik_haben_die_blattwahrscheinlichkeiten(winz):
    inst, tr = winz
    x = np.array([15 / 16, 1 / 16, 13 / 16] + [np.nan] * 4)
    k, p = RP.pfadkosten_der_politik(inst, tr, x)
    assert np.allclose(k * 16, [31, 15, 15, 15]) and np.allclose(p, 0.25)


def test_beide_gleichstandsaufloesungen_geben_gleiche_luecke_auch_bei_verschiedenen_plaenen(klein):
    """Gleichstand im Plan: zwei Pläne mit demselben Pfad-CVaR; die Lücke ist trotzdem dieselbe (E5)."""
    for inst, tr in klein:
        p = E.messe_pfad(inst, tr, 0.8)
        assert abs(p["g"][0] - p["g"][1]) < 1e-6 and p["opt_diff"] < 1e-8


def test_lieferverzug_1_verwendet_die_unterwegs_befindliche_bestellung(klein):
    """Mit L = 1 ändert eine andere Anfangsbestellung p0 den Plan; die Neuplanung am Knoten der Stufe 1 muss p0 kennen (unterwegs = Bestellung der Wurzel)."""
    inst, tr = klein[1]
    assert inst.L == 1 and inst.p0 > 0
    x, _ = SV.loese(inst, tr, inst.y0, inst.p0, "pfad", 0.8)
    inst2 = S.erzeuge_instanz(1008, T=3, L=1, rho=0.0, cv=0.3)
    inst2.p0 = 0.0
    x2, _ = SV.loese(inst2, tr, inst2.y0, inst2.p0, "pfad", 0.8)
    assert abs(x[0] - x2[0]) > 1e-6
    xr = RP.neuplanung(inst, tr, x, "pfad", 0.8, C.ZWEITES_ZIEL)
    assert np.isfinite(xr[tr.depth < tr.R]).all()
