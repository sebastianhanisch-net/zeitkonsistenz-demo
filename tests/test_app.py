"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# ------------------------------------------------------------------------------------------------------------------------------ Zusätze (unter der Vorlage)
def _set(at, art, key, wert):
    getattr(at, art)(key=key).set_value(wert)
    at.run(timeout=TIMEOUT)
    assert not at.exception, (key, wert, [str(e) for e in at.exception])


def test_jede_stufe_der_auswahlregler_und_beide_formen_laufen():
    """Jeder Wert der Stufenregler (select_slider), beide Verteilungsformen, jeder Zufalls-Seed am Rand der Zahlenfelder."""
    import zks_constants as C
    for key, optionen in (("w_alpha", C.W_ALPHA_OPTIONS), ("w_p", C.W_P_OPTIONS), ("rho_select", C.RHO_OPTIONS), ("cv_select", C.CV_OPTIONS), ("alpha_select", C.ALPHA_OPTIONS)):
        for wert in (optionen[0], optionen[-1]):
            _set(_fresh_app(), "select_slider", key, wert)
    for form in (0, 1):
        _set(_fresh_app(), "radio", "form_radio", form)
    for seed in (C.SEED_MIN, C.SEED_MAX):
        _set(_fresh_app(), "number_input", "seed_input", seed)


def test_eckfaelle_der_instanz_zusammen():
    """T = 4 mit Lieferverzug 1, ρ = 0,9, gleichen Gewichten und α = 0,99: die teuerste Kombination der Live-Rechnung."""
    at = _fresh_app()
    at.slider(key="t_slider").set_value(4)
    at.slider(key="l_slider").set_value(1)
    at.select_slider(key="rho_select").set_value(0.9)
    at.radio(key="form_radio").set_value(1)
    at.select_slider(key="alpha_select").set_value(0.99)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert len(at.metric) >= 7 and all(v for v in (m.value for m in at.metric))


def test_die_seite_zeigt_jedes_experiment_und_jedes_verdikt():
    at = _fresh_app()
    text = " ".join(m.value for m in at.markdown)
    for kopf in ("E1 · ", "E2 · ", "E3 · ", "E4 · ", "Wo die Annahmen enden"):
        assert kopf in text, kopf
    verdikte = [e.value for e in at.warning] + [e.value for e in at.success] + [e.value for e in at.info]
    assert any("Plan (x₁" in v for v in verdikte) and any("Instanzen" in v and "Teilbaum-Neuplanung" in v for v in verdikte)
    assert any("Bei α" in v and "T = 2" in v for v in verdikte)                  # E3
    assert any("verschachtelte Optimum" in v for v in verdikte)                  # E4
    assert any("Gleichstandsauflösungen" in v for v in verdikte)                 # E5
    assert [d.value for d in at.dataframe] and len(at.get("plotly_chart")) >= 7


def test_die_voreinstellung_zeigt_im_winzbeispiel_vier_komma_drei_prozent():
    at = _fresh_app()
    werte = [m.value for m in at.metric]
    assert "4,3 %" in werte and "1,4375" in werte
