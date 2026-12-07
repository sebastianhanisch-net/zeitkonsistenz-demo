"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier; dazu das Verdikt je Reglerzelle des Winzbeispiels und je Preset.

Ein Verdikt ist eine reine Funktion (Art, Text) aus gerechneten Zahlen, auch bei „keine Lücke“."""

import pytest

import zks_constants as C
import zks_evaluation as E
import zks_presets as P


def _winz(urteil, g, sn_g=(0.0, 1e-16)):
    return {"x_plan": [15 / 16, 1 / 16, 13 / 16], "x_tn": [15 / 16, 0.0, 13 / 16], "j_plan": 23 / 16, "j_tn": 24 / 16, "g": list(g), "sn_g": list(sn_g), "urteil": urteil}


# ------------------------------------------------------------------------------------------------------------------------------ Formatierung
def test_zahlenformat_mit_dezimalkomma():
    assert E.de(1.2345, 2) == "1,23" and E.de(0.0, 1) == "0,0" and E.de(-0.5, 1) == "-0,5"
    assert E.pct(1 / 23, 1) == "4,3 %" and E.pct(0.0066, 2) == "0,66 %" and E.pct(0.0, 1) == "0,0 %"


def test_urteil_luecke_schwelle_und_widerspruch():
    assert E.urteil_luecke([0.05, 0.05]) == "luecke"
    assert E.urteil_luecke([0.0, 0.0]) == "keine" and E.urteil_luecke([-1e-16, 1e-7]) == "keine"
    assert E.urteil_luecke([1e-6, 1e-6]) == "keine"                       # genau auf der Schwelle zählt nicht
    assert E.urteil_luecke([1.1e-6, 1.1e-6]) == "luecke"
    assert E.urteil_luecke([0.0, 0.03]) == "offen" and E.urteil_luecke([0.03, 0.0]) == "offen"


# ------------------------------------------------------------------------------------------------------------------------------ E1
def test_winzbeispiel_verdikt_mit_luecke_nennt_plan_tn_und_prozent():
    kind, text = E.verdict_winzbeispiel(_winz("luecke", (1 / 23, 1 / 23)))
    assert kind == "warning"
    assert "(0,9375; 0,0625; 0,8125)" in text and "Pfad-CVaR 1,4375" in text and "stattdessen 0,0000" in text and "**4,3 %**" in text and "1,5000" in text


def test_winzbeispiel_verdikt_ohne_luecke_ist_ein_erfolg_und_sagt_stimmen_ueberein():
    kind, text = E.verdict_winzbeispiel(_winz("keine", (0.0, 1e-17)))
    assert kind == "success" and "stimmen überein" in text and "nichts zu bereuen" in text


def test_winzbeispiel_verdikt_widerspruch_ist_nicht_entschieden():
    kind, text = E.verdict_winzbeispiel(_winz("offen", (0.0, 0.03)))
    assert kind == "info" and "nicht entschieden" in text


@pytest.mark.parametrize("b", range(C.W_B_MIN, C.W_B_MAX + 1))
@pytest.mark.parametrize("alpha", C.W_ALPHA_OPTIONS)
def test_verdikt_je_reglerzelle_des_winzbeispiels_folgt_der_karte(alpha, b):
    karte = E.winzbeispiel_karte(0.5)
    u = karte["urteil"][karte["b"].index(b)][karte["alpha"].index(alpha)]
    kind, text = E.verdict_winzbeispiel(E.analysiere_winzbeispiel(alpha, b, 0.5))
    assert kind == {"luecke": "warning", "keine": "success", "offen": "info"}[u] and text and "nan" not in text


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_verdikte_je_preset_sind_vollstaendig_und_ohne_nan(name):
    s = {state: C.PRESETS[name].get(spec.url_param, spec.default) for state, spec in P.SETTING_SPECS.items()}
    kind, text = E.verdict_winzbeispiel(E.analysiere_winzbeispiel(s["w_alpha"], s["w_b"], s["w_p"]))
    assert kind in ("warning", "success", "info") and "nan" not in text


# ------------------------------------------------------------------------------------------------------------------------------ E2
def test_haeufigkeit_verdikt_zweige_und_zahlen():
    leer = {"n": 0, "betroffen": 0}
    assert E.verdict_haeufigkeit(leer, 0.9, "Gruppe")[0] == "info"
    null = {"n": 30, "betroffen": 0}
    kind, text = E.verdict_haeufigkeit(null, 0.9, "T = 4")
    assert kind == "success" and "0 von 30" in text and "T = 4" in text and "α = 0,90" in text
    s = {"n": 450, "betroffen": 426, "median": 2.156, "q90": 4.569, "max": 12.339}
    kind, text = E.verdict_haeufigkeit(s, 0.9, "alle")
    assert kind == "warning" and "**426 von 450**" in text and "2,16 %" in text and "Q90 4,57 %" in text and "Maximum 12,34 %" in text and "Wurzelkriterium" in text


def test_luecke_instanz_verdikt_drei_zweige():
    kind, text = E.verdict_luecke_instanz([0.0273, 0.0273], 0.9)
    assert kind == "warning" and "**2,73 %**" in text and "α = 0,90" in text
    kind, text = E.verdict_luecke_instanz([0.0, 1e-16], 0.5)
    assert kind == "success" and "stimmen" in text and "1.0e-16" in text
    kind, text = E.verdict_luecke_instanz([0.0, 0.1], 0.5)
    assert kind == "info" and "nicht entschieden" in text


# ------------------------------------------------------------------------------------------------------------------------------ E3
def test_sweep_verdikt_nennt_anzahlen_je_t_und_den_gegenfall():
    d = E.lade_eingefroren()
    kind, text = E.verdict_sweep(d, 0.9)
    assert kind == "info" and "T = 2: 18 von 30" in text and "T = 3: 25 von 30" in text and "T = 4: 27 von 30" in text and "T = 5: 28 von 30" in text
    assert "α = 0,95" in text and "2,69 %" in text and "**nicht** monoton" in text and "0 von 30" in text and "nicht in jedem Bereich mehr Inkonsistenz" in text


# ------------------------------------------------------------------------------------------------------------------------------ E4, E5
def test_konsistenz_verdikt_nennt_median_und_minimum():
    kind, text = E.verdict_konsistenz({"nopt_ueber_opt_median": 18.109, "nopt_ueber_opt_min": 3.845}, 0.8)
    assert kind == "info" and "Median 18,1 %" in text and "3,8 %" in text and "α = 0,8" in text and "Zusatzzustand" in text


def test_gleichstand_verdikt_vier_faelle():
    k, t = E.verdict_gleichstand(0.5, [0.03, 0.03])
    assert k == "info" and "verschiedene Pläne" in t and "dieselbe Lücke" in t and "0,500" in t
    k, t = E.verdict_gleichstand(1e-9, [0.03, 0.03])
    assert "denselben Plan" in t and "dieselbe Lücke" in t
    k, t = E.verdict_gleichstand(0.5, [0.0, 0.03])
    assert "verschiedene Lücken" in t and "nicht entschieden" in t
    k, t = E.verdict_gleichstand(1e-6, [0.03, 0.03])                    # genau 1e-6 zählt nicht als verschieden
    assert "denselben Plan" in t
