"""LP-Baukasten über `highspy` (HiGHS 1.16.1, `threads = 1`): Spalten und Zeilen sammeln, ein LP lösen, Status prüfen.

Einheit ohne Modellwissen: sie kennt weder Bäume noch Kriterien. Jeder Aufruf von `solve` zählt in `ZAEHLER["lp"]` (nur Zählung, kein Einfluss auf das
Ergebnis; Zähleinheit der README: gelöste LPs). Ist das LP nicht optimal, gibt es eine Ausnahme mit dem Status, nie eine stille Zahl."""

import numpy as np
import highspy

INF = highspy.kHighsInf
ZAEHLER = {"lp": 0}


class LPBaukasten:
    """Sammelt Spalten (Grenzen, Kosten) und Zeilen (dünn besetzt, Grenzen) eines LP (Minimierung)."""

    def __init__(self):
        self.lo, self.hi, self.cost = [], [], []
        self.rows = []  # (Koeffizienten als dict Spalte -> Wert, untere Grenze, obere Grenze)

    def col(self, lo=0.0, hi=INF, cost=0.0) -> int:
        self.lo.append(lo)
        self.hi.append(hi)
        self.cost.append(cost)
        return len(self.lo) - 1

    def row(self, coefs, lo, hi) -> None:
        self.rows.append((coefs, lo, hi))

    def solve(self):
        """Löst das LP; Rückgabe (Spaltenwerte, Zielwert). `RuntimeError`, wenn der Status nicht „optimal“ ist."""
        n, m = len(self.lo), len(self.rows)
        start, index, value = [0], [], []
        rlo, rhi = [], []
        for coefs, lo, hi in self.rows:
            for j, v in coefs.items():
                index.append(j)
                value.append(v)
            start.append(len(index))
            rlo.append(lo)
            rhi.append(hi)
        lp = highspy.HighsLp()
        lp.num_col_ = n
        lp.num_row_ = m
        lp.col_cost_ = np.array(self.cost, float)
        lp.col_lower_ = np.array(self.lo, float)
        lp.col_upper_ = np.array(self.hi, float)
        lp.row_lower_ = np.array(rlo, float)
        lp.row_upper_ = np.array(rhi, float)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = np.array(start, np.int32)
        lp.a_matrix_.index_ = np.array(index, np.int32)
        lp.a_matrix_.value_ = np.array(value, float)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.passModel(lp)
        h.run()
        ZAEHLER["lp"] += 1
        status = h.getModelStatus()
        if status != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError("LP-Status " + h.modelStatusToString(status))
        return np.array(h.getSolution().col_value), float(h.getInfo().objective_function_value)
