"""
predecir.py — Lógica de predicción.

Entrada (contrato de variables):
  familia, alto, ancho, fondo, espesor, base, cerradura, tipo_puerta,
  bandejas, divisiones, techo_inclinado, n_puertas, n_cuerpos, n_casilleros,
  producto_txt, kg_total (opcional), cantidad, color.

 v4:
"""
from pathlib import Path
import joblib, numpy as np, pandas as pd, re

BASE = Path(__file__).resolve().parent.parent
ARTEFACTO = joblib.load(BASE / "models" / "modelo_costo_fabricacion.joblib")

FAMILIA_MAP = {
    "Locker": "Lockers", "LK": "Lockers", "Storage": "Storage",
    "Archivo": "Lockers", "Ropero": "Ropero", "Lockers Oficina": "Lockers Oficina",
}
CERRADURA_MAP = {
    "Cerradura estándar": "Cerradura portacandado",
    "Cerradura guantera": "Cerradura portacandado",
    "Cerradura españoleta": "Españoleta",
}
PUERTA_MAP = {
    "Puerta lisa": "Puerta Lisa",
    "Puerta malla": "Puerta Malla",
    "Puerta CNC láser": "Puerta Lisa",
}


K_ACERO_KG_POR_CM2_MM = 1.047e-5
KG_POR_BANDEJA        = 2.5
KG_POR_PUERTA         = 3.5
KG_POR_DIVISION       = 2.0
KG_POR_CUERPO_BASE    = 2.0
KG_POR_TECHO_INCL     = 4.0
KG_POR_CASILLERO      = 0.6
KG_MINIMO             = 5.0


def _predict_log(X: pd.DataFrame) -> np.ndarray:
    model = ARTEFACTO["model"]
    if ARTEFACTO.get("es_ensemble"):
        y = np.zeros(len(X))
        for p, w in model["ensemble_weighted"]:
            y += w * np.asarray(p.predict(X))
    else:
        y = np.asarray(model.predict(X))
    return np.clip(y, ARTEFACTO["clip_lo"], ARTEFACTO["clip_hi"])


def estimar_kg_total(
    alto: float, ancho: float, fondo: float, espesor: float,
    bandejas: int, n_puertas_total: int, divisiones: int,
    techo_inclinado: int, n_cuerpos: int, n_casilleros: int = 0,
) -> float:
    """Reproduce el cálculo del Excel de proyectos (ME)."""
    area_ext = 2 * (alto * ancho + alto * fondo + ancho * fondo)
    kg_cerramiento = area_ext * espesor * K_ACERO_KG_POR_CM2_MM

    kg = (
        kg_cerramiento
        + bandejas        * KG_POR_BANDEJA     * max(n_cuerpos, 1)
        + n_puertas_total * KG_POR_PUERTA
        + divisiones      * KG_POR_DIVISION    * max(n_cuerpos, 1)
        + techo_inclinado * KG_POR_TECHO_INCL
        + n_cuerpos       * KG_POR_CUERPO_BASE
        + n_casilleros    * KG_POR_CASILLERO
    )
    return max(kg, KG_MINIMO)


def _resolver_conteos(d: dict):
    """n_cuerpos / n_puertas: el texto manda si existe, si no el campo."""
    txt = str(d.get("producto_txt", "")).lower()
    mc = re.search(r"(\d+)\s*cuerpo", txt)
    mp = re.search(r"(\d+)\s*puerta", txt)
    n_cuerpos = int(mc.group(1)) if mc else int(d.get("n_cuerpos", 1) or 1)
    n_puertas = int(mp.group(1)) if mp else int(d.get("n_puertas", 0) or 0)
    n_cuerpos = max(1, n_cuerpos)
    n_puertas = max(0, n_puertas)          # 0 permitido: sin puerta
    return txt, n_cuerpos, n_puertas, n_puertas * n_cuerpos


def predecir(d: dict) -> dict:
    """Devuelve dict con costo, kg usado, fuente de kg y confianza."""
    fam = FAMILIA_MAP.get(d["familia"], d.get("familia", "Lockers"))
    cer = CERRADURA_MAP.get(d["cerradura"], d["cerradura"])
    tp  = PUERTA_MAP.get(d["tipo_puerta"], d["tipo_puerta"])

    txt, n_cuerpos, n_puertas, n_puertas_total = _resolver_conteos(d)

    alto   = float(d["alto"])
    ancho  = float(d["ancho"])
    fondo  = float(d["fondo"])
    esp    = float(d["espesor"])

    bandejas   = int(d.get("bandejas", 0))
    divisiones = int(d.get("divisiones", 1))
    techo      = int(d.get("techo_inclinado", 0))
    casilleros = int(d.get("n_casilleros", 0))

    
    kg_user = d.get("kg_total")
    if kg_user is not None and float(kg_user) > 0:
        kg_total  = float(kg_user)
        kg_fuente = "usuario"
    else:
        kg_total  = estimar_kg_total(
            alto, ancho, fondo, esp, bandejas, n_puertas_total,
            divisiones, techo, n_cuerpos, casilleros,
        )
        kg_fuente = "estimado"

    
    volumen      = alto * ancho * fondo / 1000.0
    area_m2      = 2 * (alto*ancho + alto*fondo + ancho*fondo) / 10_000.0
    ratio_kg_vol = kg_total / volumen if volumen > 0 else 0.0

    
    tiene_ruedas = int("rueda"  in txt)
    tiene_vent   = int("ventil" in txt)
    tiene_malla  = int("malla"  in txt)
    sin_puerta   = int("sin puerta" in txt)

    
    base_val  = d.get("base", "Zócalo")
    tiene_zoc = int(base_val == "Zócalo")
    tiene_pat = int(base_val == "Patas")

    row = {
        "familia":           fam,
        "cerradura":         cer,
        "base":              base_val,
        "tipo_puerta":       tp,
        "alto":              alto,
        "ancho":             ancho,
        "fondo":             fondo,
        "volumen_l":         volumen,
        "area_exterior_m2":  area_m2,
        "ratio_kg_vol":      ratio_kg_vol,
        "espesor":           esp,
        "kg_total":          kg_total,
        "log_kg_total":      float(np.log1p(kg_total)),
        "n_componentes":     float(d.get("n_componentes", 10)),
        "n_cuerpos_txt":     n_cuerpos,
        "n_puertas":         n_puertas,
        "n_puertas_total":   n_puertas_total,
        "n_casilleros":      casilleros,
        "bandejas":          bandejas,
        "divisiones":        divisiones,
        "techo_inclinado":   techo,
        "tiene_zocalo":      tiene_zoc,
        "tiene_patas":       tiene_pat,
        "tiene_ruedas":      tiene_ruedas,
        "tiene_ventilacion": tiene_vent,
        "tiene_malla_txt":   tiene_malla,
        "sin_puerta_txt":    sin_puerta,
    }

    
    for col in ARTEFACTO["features"]:
        row.setdefault(col, 0)

    X = pd.DataFrame([row])[ARTEFACTO["features"]]

    pred_log = _predict_log(X)[0]
    costo_kg = float(np.expm1(pred_log))
    costo    = costo_kg * kg_total

    return {
        "costo_fabricacion_unitario": round(costo, 2),
        "costo_kg_predicho":          round(costo_kg, 2),
        "kg_total_usado":             round(kg_total, 2),
        "kg_total_fuente":            kg_fuente,
        "mape_esperado_pct":          round(ARTEFACTO["mape_global"], 2),
        "mape_mediana_pct":           round(ARTEFACTO["mape_mediana"], 2),
        "modelo":                     ARTEFACTO["nombre"],
        "confianza_r2":               round(ARTEFACTO.get("r2", 0), 4),
    }


if __name__ == "__main__":
    print(f"[INFO] Modelo: {ARTEFACTO['nombre']}")
    print(f"[INFO] MAPE:  {ARTEFACTO['mape_global']:.2f}%  "
          f"| Mediana: {ARTEFACTO['mape_mediana']:.2f}%  "
          f"| R²: {ARTEFACTO['r2']:.3f}\n")

    base = dict(
        familia="Locker", cerradura="Cerradura estándar", base="Patas",
        tipo_puerta="Puerta lisa", espesor=0.6, ancho=40, fondo=60,
        bandejas=2, divisiones=1, techo_inclinado=0,
        n_puertas=2, n_cuerpos=1, producto_txt="Locker 1 cuerpo 2 puertas",
    )

    print("== Sensibilidad a la ALTURA (debe subir monótonamente) ==")
    prev = None
    for h in [150, 160, 170, 176, 190, 210, 240]:
        r = predecir({**base, "alto": h})
        delta = "" if prev is None else f"  Δ {r['costo_fabricacion_unitario']-prev:+.0f}"
        print(f"  alto={h:>3} cm  →  ${r['costo_fabricacion_unitario']:>10,.0f}"
              f"  (kg={r['kg_total_usado']:>6.2f} {r['kg_total_fuente']}){delta}")
        prev = r["costo_fabricacion_unitario"]

    print("\n== Sensibilidad al ANCHO ==")
    prev = None
    for w in [30, 40, 60, 80, 100, 150]:
        r = predecir({**base, "alto": 176, "ancho": w})
        delta = "" if prev is None else f"  Δ {r['costo_fabricacion_unitario']-prev:+.0f}"
        print(f"  ancho={w:>3} cm  →  ${r['costo_fabricacion_unitario']:>10,.0f}"
              f"  (kg={r['kg_total_usado']:>6.2f}){delta}")
        prev = r["costo_fabricacion_unitario"]

    print("\n== Sensibilidad al FONDO ==")
    prev = None
    for f in [40, 50, 60, 70, 90]:
        r = predecir({**base, "alto": 176, "fondo": f})
        delta = "" if prev is None else f"  Δ {r['costo_fabricacion_unitario']-prev:+.0f}"
        print(f"  fondo={f:>3} cm  →  ${r['costo_fabricacion_unitario']:>10,.0f}"
              f"  (kg={r['kg_total_usado']:>6.2f}){delta}")
        prev = r["costo_fabricacion_unitario"]

    print("\n== Sensibilidad al ESPESOR ==")
    prev = None
    for e in [0.6, 0.7, 0.8, 1.0, 1.2]:
        r = predecir({**base, "alto": 176, "espesor": e})
        delta = "" if prev is None else f"  Δ {r['costo_fabricacion_unitario']-prev:+.0f}"
        print(f"  espesor={e:>3} mm  →  ${r['costo_fabricacion_unitario']:>10,.0f}"
              f"  (kg={r['kg_total_usado']:>6.2f}){delta}")
        prev = r["costo_fabricacion_unitario"]

    r_bajo  = predecir({**base, "alto": 100})
    r_alto  = predecir({**base, "alto": 220})
    delta_pct = (r_alto["costo_fabricacion_unitario"]
                 - r_bajo["costo_fabricacion_unitario"]) \
                / r_bajo["costo_fabricacion_unitario"] * 100
    print(f"\n[CHECK] Duplicar altura 100→220 cm cambia el precio "
          f"{delta_pct:+.1f}%  "
          f"{'✓ OK' if abs(delta_pct) > 5 else '✗ FALLA (modelo insensible)'}")