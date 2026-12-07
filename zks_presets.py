"""Permalink (Begrenzen, Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Reglerwerte mit festen Stufen (`options`) rasten beim Laden aus der Adresszeile auf die nächste Stufe ein; sonst würde ein Wert wie p = 0,55 den Regler abstürzen lassen."""

import random
from dataclasses import dataclass

import streamlit as st

import zks_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


SETTING_SPECS = {
    "w_alpha": SettingSpec("wa", float, C.DEFAULT_W_ALPHA, C.W_ALPHA_OPTIONS[0], C.W_ALPHA_OPTIONS[-1], C.W_ALPHA_OPTIONS),
    "w_b": SettingSpec("wb", int, C.DEFAULT_W_B, C.W_B_MIN, C.W_B_MAX),
    "w_p": SettingSpec("wp", float, C.DEFAULT_W_P, C.W_P_OPTIONS[0], C.W_P_OPTIONS[-1], C.W_P_OPTIONS),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, C.SEED_MIN, C.SEED_MAX),
    "t_slider": SettingSpec("T", int, C.DEFAULT_T, C.T_MIN, C.T_MAX),
    "l_slider": SettingSpec("L", int, C.DEFAULT_L, C.L_MIN, C.L_MAX),
    "rho_select": SettingSpec("rho", float, C.DEFAULT_RHO, C.RHO_OPTIONS[0], C.RHO_OPTIONS[-1], C.RHO_OPTIONS),
    "cv_select": SettingSpec("cv", float, C.DEFAULT_CV, C.CV_OPTIONS[0], C.CV_OPTIONS[-1], C.CV_OPTIONS),
    "form_radio": SettingSpec("form", int, C.DEFAULT_FORM, C.FORM_MIN, C.FORM_MAX),
    "alpha_select": SettingSpec("a", float, C.DEFAULT_ALPHA, C.ALPHA_OPTIONS[0], C.ALPHA_OPTIONS[-1], C.ALPHA_OPTIONS),
}
PRESET_KEYS = {spec.url_param: state_key for state_key, spec in SETTING_SPECS.items()}


def einrasten(spec: SettingSpec, value):
    """Auf die Reglergrenzen begrenzen; bei Reglern mit festen Stufen auf die nächste Stufe."""
    if spec.options is not None:
        return min(spec.options, key=lambda o: abs(o - value))
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt und auf feste Stufen eingerastet."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            st.session_state[state_key] = einrasten(spec, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler: Ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (so vergleicht auch `aktives_preset`)."""
    for state_key, spec in SETTING_SPECS.items():
        st.session_state[state_key] = C.PRESETS[name].get(spec.url_param, spec.default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(C.SEED_MIN, C.SEED_MAX)
