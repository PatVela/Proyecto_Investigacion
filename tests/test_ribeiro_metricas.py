"""Métricas de la comparación con Ribeiro et al.: invariancia al orden con puntajes empatados y concordancia con scikit-learn."""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "cinc2020" / "baseline_ribeiro"))
from metricas import ap, f1, mejor_f1, rangos_auroc  # noqa: E402


def test_dos_registros_empatados():
    y, p = np.array([1, 0]), np.array([0.5, 0.5])
    assert ap(y, p) == pytest.approx(0.5)
    assert mejor_f1(y, p) == pytest.approx(2 / 3)                 # ningún umbral separa los dos registros: F1 = 2/3, no 1
    assert ap(y[::-1], p[::-1]) == pytest.approx(0.5)
    assert mejor_f1(y[::-1], p[::-1]) == pytest.approx(2 / 3)


def test_invariancia_al_orden_con_muchos_empates():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    p = np.round(rng.random(400), 1)                               # solo 11 valores distintos: casi todo está empatado
    ref = (ap(y, p), mejor_f1(y, p), rangos_auroc(y, p))
    for _ in range(20):
        o = rng.permutation(400)
        assert (ap(y[o], p[o]), mejor_f1(y[o], p[o]), rangos_auroc(y[o], p[o])) == pytest.approx(ref)


@pytest.mark.parametrize("decimales", [1, 2, 7])
def test_concuerda_con_sklearn(decimales):
    rng = np.random.default_rng(decimales)
    y = rng.integers(0, 2, 1000)
    p = np.round(np.clip(0.3 * y + rng.random(1000), 0, 1), decimales)
    assert ap(y, p) == pytest.approx(average_precision_score(y, p))
    assert rangos_auroc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_mejor_f1_es_alcanzable_con_un_umbral():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    p = np.round(rng.random(300), 1)
    alcanzables = [f1(y.astype(bool), p >= t) for t in np.unique(p)]
    assert mejor_f1(y, p) == pytest.approx(max(alcanzables))


def test_clase_sin_positivos():
    y, p = np.zeros(5, int), np.linspace(0, 1, 5)
    assert np.isnan(ap(y, p)) and np.isnan(rangos_auroc(y, p)) and mejor_f1(y, p) == 0.0
