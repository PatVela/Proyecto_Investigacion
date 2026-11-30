# -*- coding: utf-8 -*-
"""Métricas sin umbral de la comparación con el modelo de Ribeiro et al., separadas del script para poder probarlas sin cargar el modelo.

Todas son invariantes al orden de los registros: los puntajes empatados se tratan como un único umbral.
- rangos_auroc: AUROC por rangos promedio (Mann-Whitney), igual que antes de la corrección de empates.
- ap: Average Precision escalonada, AP = sum_k (R_k - R_{k-1}) P_k sobre los umbrales distintos. Es el mismo estimador que
  sklearn.metrics.average_precision_score, el que usa examples/cinc2020/evaluate.py para el «AUPRC» del resto del trabajo.
- mejor_f1: el F1 más alto que alcanza algún umbral; solo se evalúan cortes entre puntajes distintos.
La versión anterior de ap y mejor_f1 recorría los registros uno a uno y podía partir un grupo de puntajes iguales: el resultado
dependía del orden y el mejor F1 podía no ser alcanzable con ningún umbral.
"""
import numpy as np


def rangos_auroc(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, float)
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    o = np.argsort(p, kind="stable"); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    r = (np.bincount(inv, weights=r) / cnt)[inv]                           # rango promedio dentro de cada grupo de empates
    n1 = y.sum(); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _cortes(y, p):
    """Positivos acumulados y registros por encima de cada umbral distinto, de mayor a menor puntaje."""
    y = np.asarray(y, bool); p = np.asarray(p, float)
    o = np.argsort(-p, kind="stable"); ps, ys = p[o], y[o]
    fin = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]                    # último índice de cada grupo de puntajes iguales
    return np.cumsum(ys)[fin], fin + 1, int(ys.sum())


def ap(y, p):
    tp, k, npos = _cortes(y, p)
    if npos == 0:
        return np.nan
    rec = tp / npos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * (tp / k)))


def f1(y, pred):
    y = np.asarray(y, bool); pred = np.asarray(pred, bool)
    tp = int((y & pred).sum()); fp = int((~y & pred).sum()); fn = int((y & ~pred).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def mejor_f1(y, p):
    tp, k, npos = _cortes(y, p)
    return float(np.max(2 * tp / (k + npos)))                              # 2TP / (2TP + FP + FN), con FP = k - TP y FN = npos - TP
