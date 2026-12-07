"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Wirkung (die Hilfetexte stimmen); Zuordnung Adressparameter ↔ Regler."""

import pytest

import zks_constants as C
import zks_evaluation as E
import zks_presets as P


def _einstellungen(name):
    return {state: C.PRESETS[name].get(spec.url_param, spec.default) for state, spec in P.SETTING_SPECS.items()}


def test_jedes_preset_hat_hilfetext_und_nur_bekannte_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_presetwerte_liegen_in_den_reglergrenzen_und_auf_den_stufen():
    for name in C.PRESETS:
        for state, wert in _einstellungen(name).items():
            spec = P.SETTING_SPECS[state]
            assert P.einrasten(spec, wert) == wert, (name, state)


def test_das_erste_preset_ist_die_standardeinstellung():
    erstes = next(iter(C.PRESETS))
    assert all(_einstellungen(erstes)[s] == spec.default for s, spec in P.SETTING_SPECS.items())
    assert E.Einstellungen() == E.Einstellungen(w_alpha=C.DEFAULT_W_ALPHA, w_b=C.DEFAULT_W_B, w_p=C.DEFAULT_W_P, seed=C.DEFAULT_SEED, T=C.DEFAULT_T, L=C.DEFAULT_L,
                                                  rho=C.DEFAULT_RHO, cv=C.DEFAULT_CV, form=C.DEFAULT_FORM, alpha=C.DEFAULT_ALPHA)


def test_presets_unterscheiden_sich_voneinander():
    eins = [tuple(sorted(_einstellungen(n).items())) for n in C.PRESETS]
    assert len(set(eins)) == len(eins)


def test_setting_specs_decken_jeden_adressparameter_und_jeder_ist_eindeutig():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS) and len(P.PRESET_KEYS) == len(P.SETTING_SPECS)
    for state, spec in P.SETTING_SPECS.items():
        assert spec.lo <= spec.default <= spec.hi, state


def test_preset_winzbeispiel_mit_luecke_zeigt_vier_komma_drei_prozent():
    s = _einstellungen("Winzbeispiel mit Lücke")
    a = E.analysiere_winzbeispiel(s["w_alpha"], s["w_b"], s["w_p"])
    assert a["urteil"] == "luecke" and round(100 * min(a["g"]), 1) == 4.3


def test_preset_winzbeispiel_ohne_luecke_stimmt_ueberein():
    s = _einstellungen("Winzbeispiel ohne Lücke")
    assert s["w_b"] == 1 and E.analysiere_winzbeispiel(s["w_alpha"], s["w_b"], s["w_p"])["urteil"] == "keine"


def _instanzluecke(name):
    from zks_scenario import baue_baum, erzeuge_instanz
    s = _einstellungen(name)
    inst = erzeuge_instanz(s["seed_input"], T=s["t_slider"], L=s["l_slider"], rho=s["rho_select"], cv=s["cv_select"])
    return E.messe_pfad(inst, baue_baum(inst, s["form_radio"]), s["alpha_select"])["g"]


def test_standardinstanz_hat_eine_luecke_und_lieferverzug_1_eine_kleinere():
    standard = _instanzluecke("Winzbeispiel mit Lücke")
    verzug = _instanzluecke("Lieferverzug 1")
    assert E.urteil_luecke(standard) == "luecke" and E.urteil_luecke(verzug) == "luecke" and min(verzug) < min(standard)


def test_preset_persistente_nachfrage_hat_keine_luecke_und_t2_alpha_99_ebenfalls():
    assert E.urteil_luecke(_instanzluecke("Persistente Nachfrage, starke Streuung")) == "keine"
    assert E.urteil_luecke(_instanzluecke("T = 2, α = 0,99")) == "keine"
