"""
limpieza.py
Cambios v5: dataset v3 (176 filas).

v3 no tiene el mismo esquema que v2. Las diferencias que este archivo maneja:

  - `base` en v3 es un flag 1/0 ("tiene base"), no la categoria. La categoria
    real esta en `Tipo componente` (Patas / Zocalo). Se descarta el flag antes
    del rename para que no queden dos columnas `base`.
  - v3 no trae `zocalo` ni `Patas`: se derivan de la categoria `base`, que es
    exactamente lo que hace predecir.py en inferencia. Asi train y serve
    coinciden en vez de que el modelo vea 0 y la API calcule 1.
  - v3 no trae `n_componentes`. No es derivable de las columnas que si trae,
    asi que la feature se elimina en vez de rellenarla con una constante.
  - v3 no trae `Cantidad casilleros`: queda en 0 (en v2 solo 6 de 107 filas
    tenian casilleros).
"""
from pathlib import Path
import unicodedata, re
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT    = BASE_DIR / "data" / "DataSetVentasHistoricasv3.xlsx"
OUTPUT   = BASE_DIR / "data" / "dataset_limpio.csv"

# `Pintura Color` NO es una feature util, aunque la columna tenga datos hoy
# (8 colores, 176 filas). El precio de la pintura ya esta DENTRO del target:
# costo_materiales = acero + Pintura + cerradura, y
# costo_fabricacion = costo_materiales + Mano_de_obra (verificado, coincide en
# 154 de 176 filas). El color solo influye via ese precio, que ya se predice, y
# ademas depende de la superficie, que el modelo ya tiene. Medido con
# GroupKFold: con color 10.48% de MAPE, sin color 10.39%. Se descarta.
# Si algun dia se usa, hay que normalizar las 8 grafias ("Gris Eco"/"Gris ECO")
# y agrupar Azul Capri, Mostaza y verde menta (1-2 filas: ruido).
DROP_COLOR = True

COSTO_KG_MIN_HARD = 500
COSTO_KG_MAX_HARD = 6000


def normalizar_columna(col: str) -> str:
    col = str(col).strip().lower()
    col = "".join(
        c for c in unicodedata.normalize("NFD", col)
        if unicodedata.category(c) != "Mn"
    )
    for ch in [" ", "(", ")", ".", "/", "-"]:
        col = col.replace(ch, "_")
    while "__" in col:
        col = col.replace("__", "_")
    return col.strip("_")


def parse_money(v):
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float, np.number)):
        return float(v)
    s = str(v).strip().replace("$", "").replace(" ", "")
    if not s:
        return np.nan
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


def extraer_texto(txt) -> dict:
    s = str(txt).lower()
    mc = re.search(r"(\d+)\s*cuerpo", s)
    mp = re.search(r"(\d+)\s*puerta", s)
    n_cuerpos = int(mc.group(1)) if mc else np.nan
    n_puertas = int(mp.group(1)) if mp else np.nan
    if pd.isna(n_cuerpos) and "doble" in s:
        n_cuerpos = 2
    return {
        "n_cuerpos_txt":     n_cuerpos,
        "n_puertas_txt":     n_puertas,
        "tiene_ruedas":      int("rueda"      in s),
        "tiene_ventilacion": int("ventil"     in s),
        "tiene_malla_txt":   int("malla"      in s),
        "sin_puerta_txt":    int("sin puerta" in s),
    }


def limpiar() -> None:
    df = pd.read_excel(INPUT)
    print(f"[INFO] Filas originales: {len(df)}")
    df.columns = [normalizar_columna(c) for c in df.columns]
    df["producto_txt"] = df["productos"].astype(str)

    # En v3 `base` es un flag 1/0. Si sobrevive al rename de abajo quedan dos
    # columnas llamadas `base` y el desempate por orden decide cual gana.
    if "tipo_componente" in df.columns and "base" in df.columns:
        df = df.drop(columns=["base"])

    df = df.rename(columns={
        "categoria":            "familia",
        "alto_cm":              "alto",
        "ancho_cm":             "ancho",
        "fondo_cm":             "fondo",
        "tipo_componente":      "base",
        "tipo_puerta":          "tipo_puerta",
        "cantidad_puertas":     "n_puertas_col",
        "camtidad_casilleros":  "n_casilleros",
        "cantidad_casilleros":  "n_casilleros",
        "pintura_color":        "color",
        "tipo_cerradura":       "cerradura",
        "bandeja":              "bandejas",
        "division":             "divisiones",
        "cantidad":             "cantidad",
        "costo_fabricacion":    "costo_fabricacion",
        "precio_venta":         "precio_venta",
        "kg_total":             "kg_total",
        "espesor":              "espesor",
        "techo_inclinado":      "techo_inclinado",
        "zocalo":               "zocalo_col",
        "patas":                "patas_col",
        "n_componentes":        "n_componentes",
    })

    dups = df.columns[df.columns.duplicated()].tolist()
    if dups:
        print(f"[WARN] Duplicadas: {sorted(set(dups))} → keep first")
        df = df.loc[:, ~df.columns.duplicated(keep="first")]

    # v3 no trae las columnas zocalo/Patas: se derivan mas abajo de `base`.
    trae_zocalo = "zocalo_col" in df.columns
    trae_patas  = "patas_col" in df.columns

    num = ["alto","ancho","fondo","espesor","kg_total","cantidad",
           "n_componentes","precio_venta"]
    for c in num:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    ints = ["n_puertas_col","bandejas","techo_inclinado","divisiones",
            "n_casilleros","zocalo_col","patas_col"]
    for c in ints:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
        else:
            df[c] = 0

    df["costo_fabricacion"] = df["costo_fabricacion"].apply(parse_money)

    df = df.dropna(subset=["alto","ancho","fondo","espesor","kg_total",
                            "costo_fabricacion","cantidad","familia"])
    print(f"[INFO] Datos completos: {len(df)}")

    df = df[(df.alto  >= 30)  & (df.alto  <= 300)]
    df = df[(df.ancho >= 10)  & (df.ancho <= 250)]
    df = df[(df.fondo >= 20)  & (df.fondo <= 200)]
    df = df[(df.costo_fabricacion > 0) & (df.kg_total > 5) & (df.cantidad > 0)]
    print(f"[INFO] Tras geométricos: {len(df)}")

    df["costo_kg"] = df["costo_fabricacion"] / df["kg_total"]
    df.loc[df["costo_kg"] < 100, "costo_fabricacion"] *= 1000
    df["costo_kg"] = df["costo_fabricacion"] / df["kg_total"]

    antes = len(df)
    q01, q99 = df["costo_kg"].quantile([0.01, 0.99])
    lo = max(COSTO_KG_MIN_HARD, q01 * 0.5)
    hi = min(COSTO_KG_MAX_HARD, q99 * 2.0)
    df = df[(df.costo_kg >= lo) & (df.costo_kg <= hi)]
    print(f"[INFO] Filtro costo/kg [{lo:.0f}-{hi:.0f}]: {antes} → {len(df)}")

    for c in ["familia","color","cerradura","base","tipo_puerta"]:
        df[c] = df[c].astype(str).str.strip() if c in df.columns else "Desconocido"

    # Mismo criterio que predecir.py: la categoria `base` define zocalo y patas.
    # Se comparan sin acentos para no depender de como este escrito "Zocalo".
    if not (trae_zocalo and trae_patas):
        base_norm = (
            df["base"].astype(str).str.strip().str.lower()
            .str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("utf-8")
        )
        if not trae_zocalo:
            df["zocalo_col"] = (base_norm == "zocalo").astype(int)
        if not trae_patas:
            df["patas_col"] = (base_norm == "patas").astype(int)
        print(f"[INFO] zocalo/patas derivados de `base`: "
              f"{int(df['zocalo_col'].sum())} zocalo, {int(df['patas_col'].sum())} patas")


    feats = df["producto_txt"].apply(extraer_texto).apply(pd.Series)
    df = pd.concat([df.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)

    df["n_puertas"]     = df["n_puertas_txt"].fillna(df["n_puertas_col"]).astype(int).clip(lower=0)
    df["n_cuerpos_txt"] = df["n_cuerpos_txt"].fillna(1).astype(int).clip(lower=1)
    df["n_puertas_total"] = df["n_puertas"] * df["n_cuerpos_txt"]
    df["n_casilleros"]  = df["n_casilleros"].fillna(0).astype(int)

    # v3 no trae `n_componentes` y no se puede reconstruir de las columnas que
    # si trae (no coincide con ninguna suma de Cabeza/costados/bandeja/...).
    # Rellenarla con una constante solo agrega una feature muerta, asi que se
    # elimina del dataset en lugar de inventarla.

    df["tiene_zocalo"] = df["zocalo_col"].clip(0, 1)
    df["tiene_patas"]  = df["patas_col"].clip(0, 1)

    df["log_kg_total"]     = np.log1p(df["kg_total"])
    df["costo_kg_log"]     = np.log1p(df["costo_kg"])
    df["costo_log"]        = np.log1p(df["costo_fabricacion"])
    df["volumen_l"]        = (df["alto"] * df["ancho"] * df["fondo"]) / 1000.0
    df["area_exterior_m2"] = (
        2 * (df["alto"] * df["ancho"] + df["alto"] * df["fondo"] + df["ancho"] * df["fondo"])
    ) / 10_000.0
    df["ratio_kg_vol"]     = df["kg_total"] / df["volumen_l"].replace(0, np.nan)

    cols = [
        "familia", "cerradura", "base", "tipo_puerta",
        "alto", "ancho", "fondo", "volumen_l",
        "area_exterior_m2", "ratio_kg_vol",
        "espesor", "kg_total", "log_kg_total",
        "n_cuerpos_txt", "n_puertas", "n_puertas_total", "n_casilleros",
        "bandejas", "divisiones", "techo_inclinado",
        "tiene_zocalo", "tiene_patas",
        "tiene_ruedas", "tiene_ventilacion", "tiene_malla_txt", "sin_puerta_txt",
        
        "costo_kg", "costo_kg_log", "costo_log",
    ]
    if not DROP_COLOR:
        cols.insert(1, "color")

    df[cols].drop_duplicates().to_csv(OUTPUT, index=False)
    print(f"[INFO] Filas finales: {len(df[cols].drop_duplicates())}")
    print(f"[INFO] costo/kg: mediana={df['costo_kg'].median():.0f} "
          f"p5={df['costo_kg'].quantile(0.05):.0f} "
          f"p95={df['costo_kg'].quantile(0.95):.0f}")
    print(f"[OK] → {OUTPUT}")


if __name__ == "__main__":
    limpiar()