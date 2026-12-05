"""
predecir.py — Lógica de predicción.

Entrada (contrato de variables):
  familia, alto, ancho, fondo, espesor, base, cerradura, tipo_puerta,
  bandejas, divisiones, techo_inclinado, n_puertas, n_cuerpos, n_casilleros,
  producto_txt, kg_total (opcional), cantidad, color, usar_modelo_peso.

Resolucion del kg (de mayor a menor prioridad):
  1. kg_total del request, si es > 0
  2. modelo de peso (modelo_peso.joblib), si esta habilitado
  3. formula geometrica (estimar_kg_total)
El campo kg_total_fuente del resultado dice cual se uso.
"""
from pathlib import Path
import joblib, numpy as np, pandas as pd, re, unicodedata

BASE = Path(__file__).resolve().parent.parent
ARTEFACTO = joblib.load(BASE / "models" / "modelo_costo_fabricacion.joblib")

# El modelo de peso es opcional a proposito: si el artefacto no existe, la
# inferencia cae en la formula geometrica y el resto del pipeline sigue igual.
try:
    ARTEFACTO_PESO = joblib.load(BASE / "models" / "modelo_peso.joblib")
except FileNotFoundError:
    ARTEFACTO_PESO = None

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


# Coeficientes ajustados sobre las 176 filas de data/dataset_limpio.csv (v3)
# con minimos cuadrados no negativos ponderados por 1/kg, para minimizar el
# error RELATIVO (R2 0.716, error mediano 9.2%, MAPE 13.9%). Se pondera por
# 1/kg porque un error de kg se propaga como error relativo al costo.
#
# Los valores anteriores (K=1.047e-5, puerta 3.5 kg, bandeja 2.5 kg, ...)
# dejaban el termino geometrico 114x por debajo de los kg del historico: el
# cerramiento de un locker de 210x55x80 aportaba 0.41 kg de los 19.9 totales,
# asi que el "estimador geometrico" era en realidad un contador de puertas.
# Eso rompia la consistencia train/serve: el modelo se entrena con los kg del
# Excel (geometricos) y predecia con otra escala.
#
# El ajuste recupera K = 8.15e-4 kg/(cm2*mm) contra 7.85e-4 del acero macizo:
# 4% de diferencia. La constante anterior estaba 114x por debajo del historico.
#
# Un coeficiente en 0.0 significa que el ajuste no detecto peso marginal por
# encima del termino geometrico; no es que el componente no pese.
K_ACERO_KG_POR_CM2_MM = 8.15477e-4
KG_POR_BANDEJA        = 0.0260103
KG_POR_PUERTA         = 0.239814
KG_POR_DIVISION       = 0.580272
KG_POR_CUERPO_BASE    = 1.27074
KG_POR_TECHO_INCL     = 1.7114
KG_POR_CASILLERO      = 0.0
KG_MINIMO             = 5.0

# Tolerancia entre el modelo de peso y la geometria. Un arbol devuelve el
# borde del rango entrenado para medidas fuera del historico, y el costo
# escala con el kg: >2x de desvio ya es una cotizacion mal.
GUARD_RATIO_PESO      = 2.0

# El modelo de peso SI va por defecto: con v3 (176 filas) el residuo monótono
# baja el MAPE de punta a punta de 18.42% a 15.54% y NO agrega inversiones de
# precio (la formula tiene 2 en el barrido de altura, el modelo 1, la misma que
# produce el modelo de costo). Ver AGENTS.md.
# `usar_modelo_peso: false` por request fuerza la formula geometrica.
USAR_MODELO_PESO      = True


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
    """Estima kg_total desde la geometria y los conteos del mueble.

    Coeficientes ajustados sobre data/dataset_limpio.csv, no sobre una hoja
    de proyecto: el objetivo es reproducir la escala de kg con la que se
    entreno el modelo, no un calculo de ingenieria.
    """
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
    # `numero_puertas` es el nombre del contrato nuevo; `n_puertas` el interno.
    n_puertas = int(mp.group(1)) if mp else int(
        d.get("n_puertas", d.get("numero_puertas", 0)) or 0)
    n_cuerpos = max(1, n_cuerpos)
    n_puertas = max(0, n_puertas)          # 0 permitido: sin puerta
    return txt, n_cuerpos, n_puertas, n_puertas * n_cuerpos


def _predecir_kg_peso(fila: dict, kg_geo: float) -> float:
    """Predice kg_total corrigiendo la formula geometrica.

    El modelo devuelve log(kg_real / kg_geo), no el kg: la formula pone la
    escala y el modelo la correccion. Asi el peso sigue creciendo con el
    mueble fuera del rango entrenado.
    """
    feats = ARTEFACTO_PESO["features"]
    X = pd.DataFrame([{c: fila.get(c, 0) for c in feats}])[feats]
    log_residuo = float(np.clip(
        ARTEFACTO_PESO["model"].predict(X)[0],
        ARTEFACTO_PESO["clip_lo"], ARTEFACTO_PESO["clip_hi"],
    ))
    return max(kg_geo * float(np.exp(log_residuo)), KG_MINIMO)


def _peso_confiable(kg_modelo: float, kg_geo: float) -> bool:
    """Un arbol no extrapola: fuera del rango entrenado devuelve el borde.

    La formula geometrica si escala con el material, asi que se usa como
    ancla fisica. Si el modelo se aleja mas de GUARD_RATIO_PESO de ella, la
    prediccion no es creible y manda la geometria.
    """
    if kg_geo <= 0:
        return False
    ratio = kg_modelo / kg_geo
    return 1.0 / GUARD_RATIO_PESO <= ratio <= GUARD_RATIO_PESO


def _norm_txt(valor) -> str:
    """Minusculas, sin tildes y con espacios colapsados.

    La API y la planilla escriben distinto lo mismo ('Zocalo' / 'Zócalo',
    'Puerta lisa' / 'Puerta Lisa'). Sin normalizar, la huella del catalogo no
    coincide nunca y la capa de memoria no sirve.
    """
    s = unicodedata.normalize("NFKD", str(valor))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(s.lower().split())


def _bucket_cerradura(valor) -> str:
    """Colapsa las grafias de la planilla a la cerradura real.

    El dataset tiene cinco escrituras para dos o tres piezas ('Guantera
    estándar', 'Cerradura Guantera Estándar', 'Cerradura guantera',
    'Cerradura portacandado', 'Españoleta'), y la API habla otra. Sin esto la
    huella del catalogo nunca coincide entre lo que se ingresa y lo que se
    entreno.
    """
    s = _norm_txt(valor)
    if "espa" in s:
        return "espanola"
    if "elect" in s:
        return "electronica"
    return "portacandado"


def clave_catalogo(familia, cerradura, base, tipo_puerta, alto, ancho, fondo,
                   espesor, n_cuerpos, n_puertas_total, n_casilleros,
                   bandejas, divisiones, techo_inclinado,
                   tiene_ruedas=0, tiene_ventilacion=0, tiene_malla_txt=0,
                   sin_puerta_txt=0) -> tuple:
    """Huella exacta de una pieza: lo que la define y se conoce al cotizar.

    No incluye kg (lo aporta el usuario o se estima). Si incluye los flags que
    salen de `producto_txt`: una pieza con malla o sin puerta no es la misma que
    la lisa aunque comparta medidas, y devolverle el costo de la otra seria peor
    que estimarlo. Los flotantes se redondean para que 0.6 y 0.6000000001 sean
    la misma pieza.
    """
    return (
        _norm_txt(familia), _bucket_cerradura(cerradura), _norm_txt(base),
        _norm_txt(tipo_puerta),
        round(float(alto), 3), round(float(ancho), 3), round(float(fondo), 3),
        round(float(espesor), 4),
        int(n_cuerpos), int(n_puertas_total), int(n_casilleros),
        int(bandejas), int(divisiones), int(techo_inclinado),
        int(tiene_ruedas), int(tiene_ventilacion), int(tiene_malla_txt),
        int(sin_puerta_txt),
    )


def _familia_de_texto(txt: str) -> str:
    """Deduce la familia del texto libre del producto.

    El contrato de entrada no manda `familia`, asi que sale de `producto_txt`
    ('Lockers 3 cuerpos 5 puertas', 'Ropero ...', 'Storage ...'). Sobre el
    historico acierta 175 de 176 filas; el unico fallo es un 'Lockers Ropero'
    ambiguo. Si no reconoce nada, cae en Lockers, la familia dominante.
    """
    t = str(txt).lower()
    if "ropero" in t:
        return "Ropero"
    if "storage" in t:
        return "Storage"
    if "oficina" in t:
        return "Lockers Oficina"
    return "Lockers"


def predecir(d: dict) -> dict:
    """Devuelve dict con costo, kg usado, fuente de kg y confianza."""
    # El contrato de entrada solo trae lo que el backend conoce: la familia y
    # los cuerpos salen del texto, y las divisiones caen en su default.
    _txt_in = d.get("producto_txt", "")
    fam = FAMILIA_MAP.get(d.get("familia") or _familia_de_texto(_txt_in), "Lockers")
    cer = CERRADURA_MAP.get(d.get("cerradura", ""), d.get("cerradura", "Cerradura portacandado"))
    tp  = PUERTA_MAP.get(d.get("tipo_puerta", ""), d.get("tipo_puerta", "Puerta lisa"))

    txt, n_cuerpos, n_puertas, n_puertas_total = _resolver_conteos(d)

    alto   = float(d["alto"])
    ancho  = float(d["ancho"])
    fondo  = float(d["fondo"])
    esp    = float(d["espesor"])

    bandejas   = int(d.get("bandejas", 0))
    divisiones = int(d.get("divisiones", 1))
    techo      = int(d.get("techo_inclinado", 0))
    casilleros = int(d.get("n_casilleros",
                           d.get("numero_puertas_casilleros", 0)) or 0)

    
    volumen = alto * ancho * fondo / 1000.0
    area_m2 = 2 * (alto*ancho + alto*fondo + ancho*fondo) / 10_000.0

    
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
        "espesor":           esp,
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

    # Capa de memoria: si la pieza exacta ya se cotizo, se devuelve el costo
    # historico en lugar de estimarlo. Solo aplica cuando el request NO trae
    # kg: si el usuario manda un peso esta describiendo la pieza con un dato
    # nuevo, y en ese caso manda el modelo.
    kg_user = d.get("kg_total")
    clave = clave_catalogo(
        fam, cer, base_val, tp, alto, ancho, fondo, esp,
        n_cuerpos, n_puertas_total, casilleros, bandejas, divisiones, techo,
        tiene_ruedas, tiene_vent, tiene_malla, sin_puerta,
    )
    historico = (ARTEFACTO.get("catalogo") or {}).get(clave)
    if historico is not None and (kg_user is None or float(kg_user) <= 0):
        costo_hist = float(historico["costo"])
        kg_hist = max(float(historico["kg"]), KG_MINIMO)
        return {
            "costo_fabricacion_unitario": round(costo_hist, 2),
            "costo_kg_predicho":          round(costo_hist / kg_hist, 2),
            "kg_total_usado":             round(kg_hist, 2),
            "kg_total_fuente":            "historico",
            "costo_fuente":               "historico",
            "cantidad":                   max(1, int(d.get("cantidad", 1) or 1)),
            "mape_esperado_pct":          round(ARTEFACTO["mape_global"], 2),
            "mape_mediana_pct":           round(ARTEFACTO["mape_mediana"], 2),
            "modelo":                     ARTEFACTO["nombre"],
            "confianza_r2":               round(ARTEFACTO.get("r2", 0), 4),
        }

    # kg: manda el usuario; si no viene (o viene 0) y el modelo de peso esta
    # habilitado, el modelo; si no, la formula geometrica.
    kg_geo = estimar_kg_total(
        alto, ancho, fondo, esp, bandejas, n_puertas_total,
        divisiones, techo, n_cuerpos, casilleros,
    )

    # None (campo ausente o null) = default del modulo; False = formula.
    _flag = d.get("usar_modelo_peso")
    usar_modelo = USAR_MODELO_PESO if _flag is None else bool(_flag)
    kg_modelo = None
    if usar_modelo and ARTEFACTO_PESO is not None:
        kg_modelo = _predecir_kg_peso(row, kg_geo)

    if kg_user is not None and float(kg_user) > 0:
        kg_total, kg_fuente = float(kg_user), "usuario"
    elif kg_modelo is not None and _peso_confiable(kg_modelo, kg_geo):
        kg_total, kg_fuente = kg_modelo, "modelo"
    else:
        kg_total, kg_fuente = kg_geo, "estimado"

    row["kg_total"]     = kg_total
    row["log_kg_total"] = float(np.log1p(kg_total))
    row["ratio_kg_vol"] = kg_total / volumen if volumen > 0 else 0.0

    for col in ARTEFACTO["features"]:
        row.setdefault(col, 0)

    X = pd.DataFrame([row])[ARTEFACTO["features"]]

    pred_log = _predict_log(X)[0]
    costo_kg = float(np.expm1(pred_log))
    costo    = costo_kg * kg_total

    cantidad = max(1, int(d.get("cantidad", 1) or 1))

    return {
        "costo_fabricacion_unitario": round(costo, 2),
        "costo_kg_predicho":          round(costo_kg, 2),
        "kg_total_usado":             round(kg_total, 2),
        "kg_total_fuente":            kg_fuente,
        "costo_fuente":               "modelo",
        "cantidad":                   cantidad,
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
        tipo_puerta="Puerta lisa", espesor=0.7, ancho=40, fondo=60,
        bandejas=2, divisiones=1, techo_inclinado=0,
        n_puertas=2, n_cuerpos=1, producto_txt="Locker 1 cuerpo 2 puertas",
    )

    print("== Sensibilidad a la ALTURA (ver monotonia abajo) ==")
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

    # El modelo de costo predice costo/kg y multiplica por kg: no hay forma de
    # restringirlo para que el PRECIO sea monotono, asi que puede quedar alguna
    # inversion chica. Lo que no se acepta es una caida que un cliente note.
    TOLERANCIA_INVERSION = 1.0   # %
    print("\n== [CHECK] monotonia del precio ==")
    peor_pct, peor_caso = 0.0, ""
    for campo, valores in (
            ("alto", [150, 160, 170, 176, 190, 210, 240]),
            ("ancho", [30, 40, 60, 80, 100, 150]),
            ("fondo", [40, 50, 60, 70, 90]),
            ("espesor", [0.6, 0.7, 0.8, 1.0, 1.2])):
        costos = [predecir({**base, "alto": 176, campo: v})
                  ["costo_fabricacion_unitario"] for v in valores]
        for a, b, va, vb in zip(costos, costos[1:], valores, valores[1:]):
            caida = (b - a) / a * 100
            if caida < peor_pct:
                peor_pct, peor_caso = caida, f"{campo} {va}→{vb}"
    if peor_caso:
        print(f"  peor inversion: {peor_caso}  {peor_pct:+.2f}%")
    print(f"[CHECK] ninguna inversion supera {TOLERANCIA_INVERSION:.0f}%  "
          f"{'✓ OK' if peor_pct >= -TOLERANCIA_INVERSION else '✗ FALLA'}")

    area_ref = 2 * (210 * 55 + 210 * 80 + 55 * 80)
    kg_geo = area_ref * 0.6 * K_ACERO_KG_POR_CM2_MM
    kg_acero = area_ref * 0.6 * 7.85e-4
    ratio_geo = kg_geo / kg_acero
    print(f"[CHECK] cerramiento 210x55x80 @0.6 mm = {kg_geo:.1f} kg "
          f"(acero macizo {kg_acero:.1f} kg, x{ratio_geo:.2f})  "
          f"{'✓ OK' if 0.7 <= ratio_geo <= 1.4 else '✗ FALLA (la geometria no pesa)'}")

    _df = pd.read_csv(BASE / "data" / "dataset_limpio.csv")
    print(f"\n== [CHECK] kg geometrico vs kg del historico ({len(_df)} filas de v3) ==")
    # Chequeo de distribucion, no de 3 anclas elegidas a mano: el estimador se
    # ajusto sobre estas mismas filas, asi que mide consistencia de escala, no
    # generalizacion. Lo que previene es la falla historica: coeficientes 114x
    # por debajo del kg del Excel, que dejaban el termino geometrico en 0.4 kg
    # sobre 20. Si eso vuelve a pasar, la mediana se dispara.
    _rel = []
    for _r in _df.itertuples():
        _est = estimar_kg_total(
            _r.alto, _r.ancho, _r.fondo, _r.espesor, _r.bandejas,
            _r.n_puertas_total, _r.divisiones, _r.techo_inclinado,
            max(int(_r.n_cuerpos_txt), 1), _r.n_casilleros)
        _rel.append((abs(_est - _r.kg_total) / _r.kg_total * 100, _est, _r))
    _err = np.array([e for e, _, _ in _rel])
    print(f"  mediana {np.median(_err):5.2f}%   p90 {np.percentile(_err, 90):5.2f}%   "
          f"MAPE {_err.mean():5.2f}%   n={len(_err)}")
    _ok_dist = np.median(_err) <= 20 and np.percentile(_err, 90) <= 45
    print(f"  peores casos (se muestran, no se esconden):")
    for _e, _est, _r in sorted(_rel, reverse=True, key=lambda t: t[0])[:3]:
        print(f"    {_r.alto:.0f}x{_r.ancho:.0f}x{_r.fondo:.0f} "
              f"{_r.n_puertas_total:.0f}p {_r.n_cuerpos_txt:.0f}c  "
              f"real {_r.kg_total:6.1f}  est {_est:6.1f}  err {_e:5.1f}%")
    print(f"[CHECK] escala del kg geometrico  "
          f"{'✓ OK' if _ok_dist else '✗ FALLA (el estimador no reproduce el kg del historico)'}")

    if ARTEFACTO_PESO is not None:
        print(f"\n== [CHECK] modelo de peso ({ARTEFACTO_PESO['nombre']} monótono, "
              f"MAPE {ARTEFACTO_PESO['mape_global']:.2f}% vs geometria "
              f"{ARTEFACTO_PESO.get('mape_geometrica', 0):.2f}%) ==")

        mueble = dict(familia="Locker", cerradura="Cerradura estándar",
                      base="Patas", tipo_puerta="Puerta lisa", espesor=0.7,
                      alto=176, ancho=40, fondo=60, bandejas=2, divisiones=1,
                      techo_inclinado=0, n_puertas=2, n_cuerpos=1,
                      producto_txt="Locker 1 cuerpo 2 puertas")

        chequeos = []

        def _probar(etiqueta, entrada, fuente_ok):
            r = predecir(entrada)
            ok = r["kg_total_fuente"] == fuente_ok
            chequeos.append(ok)
            print(f"  {etiqueta:42s} kg={r['kg_total_usado']:7.2f} "
                  f"fuente={r['kg_total_fuente']:8s} "
                  f"{'✓' if ok else f'✗ se esperaba {fuente_ok}'}")

        # Orden de resolucion del kg: usuario > modelo > geometria.
        _probar("default sin kg -> modelo", mueble, "modelo")
        _probar("kg=0 -> modelo", {**mueble, "kg_total": 0}, "modelo")
        _probar("kg=50 -> usuario", {**mueble, "kg_total": 50.0}, "usuario")
        _probar("usar_modelo_peso=false -> geometria",
                {**mueble, "usar_modelo_peso": False}, "estimado")

        if ARTEFACTO_PESO.get("mape_global", 99) >= ARTEFACTO_PESO.get(
                "mape_geometrica", 0):
            print("  ✗ el modelo no supera a la formula: no deberia ir por defecto")
            chequeos.append(False)

        # La garantia del artefacto es que el KG sube con el tamano. El costo
        # puede tener inversiones propias del modelo de costo; lo que no se
        # acepta es que el modelo de peso las agregue.
        alturas = list(range(120, 255, 10))
        kg_mod = [predecir({**mueble, "alto": h})["kg_total_usado"] for h in alturas]
        inv_kg = sum(b < a - 1e-9 for a, b in zip(kg_mod, kg_mod[1:]))

        costos_geo = [predecir({**mueble, "alto": h, "usar_modelo_peso": False})
                      ["costo_fabricacion_unitario"] for h in alturas]
        inv_geo = sum(b < a for a, b in zip(costos_geo, costos_geo[1:]))
        costos_mod = [predecir({**mueble, "alto": h})
                      ["costo_fabricacion_unitario"] for h in alturas]
        inv_mod = sum(b < a for a, b in zip(costos_mod, costos_mod[1:]))

        print(f"  kg del modelo 120→250 cm: inversiones {inv_kg}  "
              f"({alturas[0]}cm {kg_mod[0]:.1f} kg → {alturas[-1]}cm {kg_mod[-1]:.1f} kg)")
        print(f"  precio 120→250 cm: inversiones geometria {inv_geo} | modelo {inv_mod}")
        chequeos.append(inv_kg == 0)
        chequeos.append(inv_mod <= inv_geo)

        print(f"[CHECK] modelo de peso  "
              f"{'✓ OK' if all(chequeos) else f'✗ FALLA ({chequeos.count(False)})'}")

    # Capa de memoria: una pieza exacta del historico no se estima, se recuerda.
    print(f"\n== [CHECK] catalogo de piezas historicas "
          f"({ARTEFACTO.get('catalogo_piezas', 0)} unicas) ==")
    historica = dict(familia="Locker", cerradura="Cerradura estándar",
                     base="Patas", tipo_puerta="Puerta lisa", espesor=0.6,
                     alto=176, ancho=40, fondo=60, bandejas=2, divisiones=1,
                     techo_inclinado=0, n_puertas=2, n_cuerpos=1,
                     producto_txt="Locker 1 cuerpo 2 puertas")
    ph = predecir(historica)
    pn = predecir({**historica, "espesor": 0.7})
    pk = predecir({**historica, "kg_total": 20.26})
    print(f"  pieza historica      ${ph['costo_fabricacion_unitario']:>10,.0f}  "
          f"costo={ph['costo_fuente']:9s} kg={ph['kg_total_usado']:7.2f} "
          f"({ph['kg_total_fuente']})")
    print(f"  variante esp 0.7     ${pn['costo_fabricacion_unitario']:>10,.0f}  "
          f"costo={pn['costo_fuente']:9s} kg={pn['kg_total_usado']:7.2f} "
          f"({pn['kg_total_fuente']})")
    print(f"  historica con kg     ${pk['costo_fabricacion_unitario']:>10,.0f}  "
          f"costo={pk['costo_fuente']:9s} kg={pk['kg_total_usado']:7.2f} "
          f"({pk['kg_total_fuente']})")
    # La pieza historica tiene que devolver su costo real; la variante y el kg
    # explicito tienen que caer al modelo.
    _ok_cat = (ph["costo_fuente"] == "historico"
               and abs(ph["costo_fabricacion_unitario"] - 36755) < 1
               and pn["costo_fuente"] == "modelo"
               and pk["costo_fuente"] == "modelo")
    print(f"[CHECK] catalogo + respaldo al modelo  "
          f"{'✓ OK' if _ok_cat else '✗ FALLA'}")