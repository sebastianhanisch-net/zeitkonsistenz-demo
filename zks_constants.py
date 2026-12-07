"""Konstanten: Regler-Grenzen, feste Annahmen, Messraster, Farben und Presets."""

# --- Regler (Seitenleiste) ---------------------------------------------------------------------------------------------------------------------
# Winzbeispiel (E1): Konfidenzniveau, Fehlmengenkosten, Wahrscheinlichkeit der Nachfrage 1
W_ALPHA_OPTIONS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
W_B_MIN, W_B_MAX = 1, 5
W_P_OPTIONS = (0.3, 0.4, 0.5, 0.6, 0.7)
DEFAULT_W_ALPHA, DEFAULT_W_B, DEFAULT_W_P = 0.5, 3, 0.5

# Zufallsinstanz (E2 bis E5): Zufalls-Seed, Stufen, Lieferverzug, Persistenz, Streuung, Verteilungsform, Konfidenzniveau
SEED_MIN, SEED_MAX, DEFAULT_SEED = 1, 99999, 1007
T_MIN, T_MAX, DEFAULT_T = 2, 4, 3          # live nur bis T = 4 (121 Knoten); das eingefrorene Raster und der Sweep reichen weiter
L_MIN, L_MAX, DEFAULT_L = 0, 1, 0
RHO_OPTIONS = (0.0, 0.3, 0.5, 0.7, 0.9)
DEFAULT_RHO = 0.5
CV_OPTIONS = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45)
DEFAULT_CV = 0.3
FORM_MIN, FORM_MAX, DEFAULT_FORM = 0, 1, 0  # 0 = Gauß-Hermite, 1 = gleiche Gewichte
ALPHA_OPTIONS = (0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)   # das α-Gitter des Sweeps (E3) und die Auswahl für E2, E4 und E5
DEFAULT_ALPHA = 0.9

# --- feste Annahmen ----------------------------------------------------------------------------------------------------------------------------
TOL_LUECKE = 1e-6          # „weicht mit Wertverlust ab“: relative Lücke über dieser Schwelle bei BEIDEN Gleichstandsauflösungen
ZWEITES_ZIEL = 1e-6        # Gewicht der erwarteten Kosten als zweites Ziel (+ und −)
ALPHAS_RASTER = (0.5, 0.8, 0.9)

# --- Messraster (eingefroren in data/zks_frozen.json, Erzeuger tools/zks_make_tables.py) --------------------------------------------------------
RASTER_SEEDS = tuple(range(1001, 1451))      # 150 + 300 Instanzen, T und L, rho, cv aus dem Seed gezogen
SWEEP_T = (2, 3, 4, 5)
SWEEP_SEEDS = tuple(range(2001, 2031))       # 30 Instanzen je T
SWEEP_ALPHAS = ALPHA_OPTIONS
FORMEN_SEEDS = tuple(range(4001, 4061))      # 60 Instanzen, beide Verteilungsformen
FROZEN_DATEI = "data/zks_frozen.json"

COLOR_PLAN = "#2F6B65"
COLOR_TN = "#C0504D"
COLOR_SN = "#4c78a8"
COLOR_NEUTRAL = "rgba(150,150,150,0.55)"

# Schnellstart: Schlüssel sind die Adress-Parameter aus zks_presets.SETTING_SPECS; nicht genannte Regler stehen auf ihrem Standardwert.
PRESETS = {
    "Winzbeispiel mit Lücke": {"wa": 0.5, "wb": 3, "wp": 0.5},
    "Winzbeispiel ohne Lücke": {"wb": 1},
    "Lieferverzug 1": {"L": 1},
    "Persistente Nachfrage, starke Streuung": {"rho": 0.9, "cv": 0.45},
    "T = 2, α = 0,99": {"T": 2, "a": 0.99},
}
PRESET_HELP = {
    "Winzbeispiel mit Lücke": "Das Beispiel von Hand: α = 0,5, Fehlmengenkosten 3, Nachfrage 1 mit Wahrscheinlichkeit 0,5. Die Teilbaum-Neuplanung weicht vom Plan ab.",
    "Winzbeispiel ohne Lücke": "Fehlmengenkosten 1: Plan und Teilbaum-Neuplanung stimmen überein.",
    "Lieferverzug 1": "Zufallsinstanz mit einer Periode Lieferverzug; für diese Instanz bei α = 0,9 ist die Lücke der Teilbaum-Neuplanung kleiner als ohne Verzug (0,40 gegen 2,72 %).",
    "Persistente Nachfrage, starke Streuung": "Zufallsinstanz mit ρ = 0,9 und Variationskoeffizient 0,45: hier gibt es keine Lücke. Ein Fall, in dem die Teilbaum-Neuplanung dem Plan folgt; das ist eine Ausnahme: bei dieser Persistenz und Streuung (ρ ab 0,8, δ ab 0,38) haben im Raster 6 von 9 Instanzen bei α = 0,9 eine Lücke.",
    "T = 2, α = 0,99": "Zwei Stufen und α = 0,99: der Tail ist kleiner als jede Blattmasse, der Plan wird befolgt.",
}
