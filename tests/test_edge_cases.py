"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): kleinste Bäume, Grenzen der Regler, Gleichstände, Gewicht 0, Lieferverzug an der Grenze."""

import numpy as np
import pytest

import zks_constants as C
import zks_criteria as K
import zks_evaluation as E
import zks_presets as P
import zks_replan as RP
import zks_scenario as S
import zks_solve as SV


def test_kleinster_baum_t1_hat_keine_neuplanung_und_die_wurzelentscheidung_ist_der_plan():
    inst = S.erzeuge_instanz(1007, T=1, L=0, rho=0.0, cv=0.3)
    tr = S.baue_baum(inst)
    x, _ = SV.loese(inst, tr, inst.y0, inst.p0, "pfad", 0.9)
    xr = RP.neuplanung(inst, tr, x, "pfad", 0.9, C.ZWEITES_ZIEL)
    assert np.array_equal(x[:1], xr[:1]) and RP.relative_luecke(inst, tr, x, xr, "pfad", 0.9) == 0.0


def test_genau_zwei_stufen_hat_neuplanung_nur_an_den_drei_knoten_der_stufe_1():
    inst = S.erzeuge_instanz(1007, T=2, L=0, rho=0.5, cv=0.3)
    tr = S.baue_baum(inst)
    x, _ = SV.loese(inst, tr, inst.y0, inst.p0, "pfad", 0.9)
    xr = RP.neuplanung(inst, tr, x, "pfad", 0.9, 0.0)
    assert np.isfinite(xr[: 1 + 3]).all() and np.isnan(xr[4:]).all()


def test_regler_extremwerte_geben_loesbare_instanzen():
    for kw in ({"T": C.T_MIN, "L": 1, "rho": C.RHO_OPTIONS[-1], "cv": C.CV_OPTIONS[-1]}, {"T": C.T_MAX, "L": 0, "rho": 0.0, "cv": C.CV_OPTIONS[0]}):
        inst = S.erzeuge_instanz(C.SEED_MAX, **kw)
        tr = S.baue_baum(inst)
        for a in (C.ALPHA_OPTIONS[0], C.ALPHA_OPTIONS[-1]):
            x, _ = SV.loese(inst, tr, inst.y0, inst.p0, "pfad", a)
            assert np.isfinite(x[tr.depth < tr.R]).all()


def test_seed_grenzen():
    for s in (C.SEED_MIN, C.SEED_MAX):
        i = S.erzeuge_instanz(s)
        assert i.T in (3, 4) and i.U > 0


def test_nachfrage_bei_null_abgeschnitten_hat_nie_negative_nachfrage():
    inst = S.erzeuge_instanz(1007, T=4, L=0, rho=0.9, cv=0.45)
    tr = S.baue_baum(inst)
    assert tr.dem.min() >= 0.0 and tr.prob[tr.depth == tr.R].sum() == pytest.approx(1.0)


def test_cvar_mit_alpha_null_ist_der_erwartungswert_und_mit_alpha_nahe_eins_das_maximum():
    v, p = np.array([1.0, 2.0, 9.0]), np.array([0.5, 0.3, 0.2])
    assert K.cvar_diskret(v, p, 0.0) == pytest.approx(float(v @ p)) and K.cvar_diskret(v, p, 1 - 1e-9) == pytest.approx(9.0)


def test_gleichstandsgewicht_null_loest_ohne_zweites_ziel(winz):
    inst, tr = winz
    x, eta = SV.loese(inst, tr, 0.0, 0.0, "pfad", 0.5, zweites_ziel=0.0)
    assert K.kriterium(inst, tr, x, 0.0, 0.0, "pfad", 0.5) == pytest.approx(23 / 16)


def test_winzbeispiel_bei_b_gleich_h_gibt_keine_luecke():
    a = E.analysiere_winzbeispiel(0.5, 1, 0.5)
    assert a["urteil"] == "keine" and max(a["g"]) < 1e-6


def test_einrasten_begrenzt_und_rastet_auf_stufen():
    spec = P.SETTING_SPECS
    assert P.einrasten(spec["w_p"], 0.55) in (0.5, 0.6) and P.einrasten(spec["w_p"], 5.0) == 0.7 and P.einrasten(spec["w_p"], -1.0) == 0.3
    assert P.einrasten(spec["w_b"], 99) == C.W_B_MAX and P.einrasten(spec["w_b"], -3) == C.W_B_MIN
    assert P.einrasten(spec["t_slider"], 9) == C.T_MAX and P.einrasten(spec["seed_input"], 0) == C.SEED_MIN
    assert P.einrasten(spec["alpha_select"], 0.96) == 0.95 and P.einrasten(spec["rho_select"], 0.42) == 0.5


def test_ungueltige_werte_in_der_adresszeile_stuerzen_nicht_ab():
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=300)
    at.query_params["wp"] = "abc"
    at.query_params["wb"] = "99"
    at.query_params["a"] = "0.96"
    at.query_params["T"] = "7"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state["w_b"] == C.W_B_MAX and at.session_state["alpha_select"] == 0.95 and at.session_state["t_slider"] == C.T_MAX and at.session_state["w_p"] == C.DEFAULT_W_P
