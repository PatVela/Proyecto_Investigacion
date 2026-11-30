# -*- coding: utf-8 -*-
"""Recalcula, SIN volver a ejecutar ningún modelo, las métricas de la comparación con Ribeiro et al. a partir de las predicciones guardadas:
las probabilidades del modelo de Ribeiro que escribió comparar_ribeiro_cd.py y las de P3 (runs/t19/eval/p3_C y p3_D). Mismos registros, clases,
definiciones de etiqueta (R desde la cabecera, G agrupadas de P3) y remuestreos (1 000, semilla 0 por origen) que la comparación original.

Calcula cada métrica dos veces: con la versión anterior de AP y mejor F1 (recorría registro a registro y partía los empates) y con la corregida
(metricas.py). El AUROC usa la misma función en ambos casos; se compara con el valor publicado para comprobar que no cambia.
Escribe en <salida>: comparacion_ribeiro_vs_P3_{C,D}.csv (mismo formato que la original, con las métricas corregidas) y
diferencias_antes_despues.csv (publicado, anterior recalculado, corregido y diferencia para cada métrica afectada).
Uso: python recalcular_metricas_ribeiro.py <probabilidades_ribeiro> <datos_challenge2021> <eval P3 (runs/t19/eval)> <comparacion_publicada> <salida>"""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metricas import rangos_auroc, ap, f1, mejor_f1

PROB, CH, EVAL, PUB, OUT = (Path(a) for a in sys.argv[1:6])
OUT.mkdir(parents=True, exist_ok=True)
BASE = CH / "physionet.org" / "files" / "challenge-2021" / "1.0.3" / "training"
CLASES = ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]                        # orden de salida del modelo (ribeiro_pytorch.CLASES)
CODIGOS = {"1dAVb": {"270492004"}, "RBBB": {"59118001", "713427006"}, "LBBB": {"164909002", "733534002"}, "SB": {"426177001"}, "AF": {"164889003"}, "ST": {"427084000"}}
CLASE_NUESTRA = {"1dAVb": "AVBlock", "RBBB": "BBB", "LBBB": "BBB", "SB": "SB", "AF": "AF", "ST": "STach"}
EQUIV = {"ST": "equivalente (mismo código SNOMED)", "AF": "P3 agrupa más códigos (flutter y otros)", "SB": "P3 agrupa más códigos (otros de bradicardia y nodo sinusal)",
         "1dAVb": "no comparable: AVBlock de P3 incluye otros bloqueos", "RBBB": "no comparable: BBB de P3 agrupa derecha, izquierda e incompletos", "LBBB": "no comparable: BBB de P3 agrupa derecha, izquierda e incompletos"}


def ap_anterior(y, p):                                                      # versión publicada en R11 (con el defecto de empates), solo para comparar
    o = np.argsort(-p, kind="stable"); ys = y[o]
    tp = np.cumsum(ys); prec = tp / np.arange(1, len(ys) + 1)
    return np.nan if ys.sum() == 0 else float((prec * ys).sum() / ys.sum())


def mejor_f1_anterior(y, p):
    o = np.argsort(-p, kind="stable"); ys = y[o]; tp = np.cumsum(ys); k = np.arange(1, len(ys) + 1); fn = ys.sum() - tp
    return float(np.max(2 * tp / (2 * tp + (k - tp) + fn)))


def dx_de(hea):
    for linea in hea.read_text().splitlines():
        if linea.startswith("# Dx:") or linea.startswith("#Dx:"):
            return {c.strip() for c in linea.split(":", 1)[1].split(",") if c.strip()}
    return set()


q = lambda v: f"{np.nanpercentile(v, 2.5):.4f} a {np.nanpercentile(v, 97.5):.4f}"
CAB = ["variante_de_entrada_de_Ribeiro", "origen", "definicion_de_etiqueta", "clase_Ribeiro", "clase_P3", "equivalencia", "n", "positivos", "AUROC_P3", "AUROC_Ribeiro", "dif_AUROC_R_menos_P3", "IC95_dif_AUROC",
       "AUPRC_P3", "AUPRC_Ribeiro", "dif_AUPRC_R_menos_P3", "IC95_dif_AUPRC", "F1_P3_umbral_validacion", "F1_Ribeiro_umbral_0.5", "F1_P3_mejor_umbral_en_estos_datos", "F1_Ribeiro_mejor_umbral_en_estos_datos"]
AFECTADAS = ["AUROC_P3", "AUROC_Ribeiro", "dif_AUROC_R_menos_P3", "IC95_dif_AUROC", "AUPRC_P3", "AUPRC_Ribeiro", "dif_AUPRC_R_menos_P3", "IC95_dif_AUPRC",
             "F1_P3_mejor_umbral_en_estos_datos", "F1_Ribeiro_mejor_umbral_en_estos_datos"]
dif = [["variante", "origen", "definicion", "clase", "metrica", "publicado", "anterior_recalculado", "corregido", "corregido_menos_anterior"]]
for origen, (carpeta, p3) in {"C": ("chapman_shaoxing", "p3_C"), "D": ("ningbo", "p3_D")}.items():
    filas_p3 = list(csv.DictReader(open(EVAL / p3 / "predictions_test.csv", encoding="utf-8")))
    nombres = [r["record_name"] for r in filas_p3]
    PV = {}
    for v_ in ("A", "B"):
        filas_r = list(csv.DictReader(open(PROB / f"probabilidades_ribeiro_{origen}_variante{v_}.csv", encoding="utf-8")))
        assert [r["record_name"] for r in filas_r] == nombres, f"{origen}{v_}: los registros no están en el mismo orden que en P3"
        PV[v_] = np.array([[float(r[c]) for c in CLASES] for r in filas_r])
    idx = {}
    for h in (h for g in sorted((BASE / carpeta).glob("g*")) for h in g.glob("*.hea")):
        idx[h.stem] = h
        idx.setdefault(h.read_text().split(maxsplit=1)[0], h)          # nombre del registro en la cabecera (S23074 está en JS23074.hea en algunas copias)
    dxs = [dx_de(idx[n_]) for n_ in nombres]
    umbral = {r["class"]: float(r["threshold"]) for r in csv.DictReader(open(EVAL / p3 / "thresholds_validation.csv", encoding="utf-8"))}
    publicado = {(r[CAB[0]], r[CAB[2]], r[CAB[3]]): r for r in csv.DictReader(open(PUB / f"comparacion_ribeiro_vs_P3_{origen}.csv", encoding="utf-8"))}
    rng = np.random.default_rng(0); n = len(nombres); ib = [rng.integers(0, n, n) for _ in range(1000)]   # los mismos remuestreos que la comparación original
    filas, macro = [CAB], {}
    for var in ("A", "B"):
        for cls_r in CLASES:
            cn = CLASE_NUESTRA[cls_r]
            p_r = PV[var][:, CLASES.index(cls_r)]; p_n = np.array([float(r[f"prob_{cn}"]) for r in filas_p3])
            for defn in ("R", "G"):
                if defn == "G" and cls_r in ("RBBB", "LBBB"):
                    continue
                y = np.array([len(dx & CODIGOS[cls_r]) > 0 for dx in dxs]) if defn == "R" else np.array([int(r[f"true_{cn}"]) == 1 for r in filas_p3])
                res = {}
                for etiqueta, f_ap, f_mf1 in (("anterior", ap_anterior, mejor_f1_anterior), ("corregido", ap, mejor_f1)):
                    au_n, au_r, ap_n, ap_r = rangos_auroc(y, p_n), rangos_auroc(y, p_r), f_ap(y, p_n), f_ap(y, p_r)
                    d_au = np.array([rangos_auroc(y[i], p_r[i]) - rangos_auroc(y[i], p_n[i]) for i in ib]) if etiqueta == "corregido" else None
                    d_ap = np.array([f_ap(y[i], p_r[i]) - f_ap(y[i], p_n[i]) for i in ib])
                    res[etiqueta] = dict(au_n=au_n, au_r=au_r, ap_n=ap_n, ap_r=ap_r, d_au=d_au, d_ap=d_ap, f1_n=f1(y, p_n >= umbral[cn]), f1_r=f1(y, p_r >= 0.5),
                                         fila=[var, origen, defn, cls_r, cn, EQUIV[cls_r], n, int(y.sum()), f"{au_n:.4f}", f"{au_r:.4f}", f"{au_r - au_n:+.4f}", None,
                                               f"{ap_n:.4f}", f"{ap_r:.4f}", f"{ap_r - ap_n:+.4f}", q(d_ap), f"{f1(y, p_n >= umbral[cn]):.4f}", f"{f1(y, p_r >= 0.5):.4f}",
                                               f"{f_mf1(y, p_n):.4f}", f"{f_mf1(y, p_r):.4f}"])
                res["anterior"]["d_au"] = res["corregido"]["d_au"]                 # el AUROC no depende de la corrección
                for e in res.values():
                    e["fila"][11] = q(e["d_au"])
                macro[(var, defn, cls_r)] = res["corregido"]
                filas.append(res["corregido"]["fila"])
                pub = publicado[(var, defn, cls_r)]
                for k_ in AFECTADAS:
                    j = CAB.index(k_); a_, c_ = res["anterior"]["fila"][j], res["corregido"]["fila"][j]
                    d = "" if "a" in str(c_) else f"{float(c_) - float(a_):+.4f}"
                    dif.append([var, origen, defn, cls_r, k_, pub[k_], a_, c_, d])
    for var, defn in ((v_, d_) for v_ in ("A", "B") for d_ in ("R", "G")):     # macro sobre ST, AF y SB, al final y en el mismo orden que la comparación original
        g = [macro[(var, defn, c_)] for c_ in ("ST", "AF", "SB")]
        m_au_n, m_au_r = np.mean([x["au_n"] for x in g]), np.mean([x["au_r"] for x in g]); m_ap_n, m_ap_r = np.mean([x["ap_n"] for x in g]), np.mean([x["ap_r"] for x in g])
        d_au = np.mean([x["d_au"] for x in g], axis=0); d_ap = np.mean([x["d_ap"] for x in g], axis=0)
        filas.append([var, origen, defn, "macro(ST,AF,SB)", "macro(STach,AF,SB)", "tres clases: una equivalente y dos aproximadas", n, "", f"{m_au_n:.4f}", f"{m_au_r:.4f}", f"{m_au_r - m_au_n:+.4f}", q(d_au),
                      f"{m_ap_n:.4f}", f"{m_ap_r:.4f}", f"{m_ap_r - m_ap_n:+.4f}", q(d_ap), f"{np.mean([x['f1_n'] for x in g]):.4f}", f"{np.mean([x['f1_r'] for x in g]):.4f}", "", ""])
    with open(OUT / f"comparacion_ribeiro_vs_P3_{origen}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(filas)
    print(f"{origen}: {n} registros, {len(filas) - 1} filas", flush=True)
with open(OUT / "diferencias_antes_despues.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f, lineterminator="\n").writerows(dif)
