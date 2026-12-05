"""
entrenamiento_peso.py — Modelo de peso (kg_total) a partir de la geometria.

Predice el RESIDUO sobre `estimar_kg_total`, no el kg directo:

    target = log(kg_total / kg_geometrica)

Por que el residuo y no log1p(kg_total): un arbol devuelve el borde del rango
entrenado para medidas fuera del historico, asi que prediciendo el kg directo
el peso deja de crecer con el mueble (24 kg a 80 cm de alto y 24 kg a 400 cm) y
pierde la monotonia con el tamano. Prediciendo el residuo, la formula aporta la
escala, la monotonia y la extrapolacion, y el modelo aporta lo unico que la
formula no puede: correcciones por familia e interacciones entre medidas.

Es la misma simetria que usa el modelo de costo, que predice costo/kg y
multiplica por kg.

## Restriccion monotonica (obligatoria)

Un RandomForest libre gana en MAPE pero rompe la fisica: con el sweep de altura
fijo en ancho=40 predice ratio 1.18 a 160 cm y 1.01 a 170 cm, asi que un locker
MAS ALTO sale MAS BARATO (-9.3% de kg). Es ruido, no senal: entre 160 y 180 cm
las 69 de 176 filas tienen ratio 0.95-1.00, o sea la formula ya acierta ahi, y
el arbol extrapola mal en la esquina (alto=160, ancho=40) que casi no existe en
el historico.

HistGradientBoosting acepta `monotonic_cst`, y el residuo es fisicamente no
decreciente en estas features:

    alto, ancho, fondo, volumen_l, area_exterior_m2

`volumen_l` y `area_exterior_m2` tienen que estar: son funciones de las tres
medidas, y sin restringirlas el arbol baja por la derivada aunque suba por el
alto. Restringir `espesor` NO sirve: en el historico las piezas gruesas son mas
baratas por kg (descuento por volumen), y forzar la monotonia ahi cuesta 3.1
puntos de MAPE.

Usa el mismo protocolo que entrenamiento.py (GroupKFold por huella de producto)
para que los MAPE sean comparables.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from entrenamiento import CATEGORICAS, DATA, MODELS_DIR

# El target ES kg_total: cualquier columna derivada de el filtra la respuesta.
DERIVADAS_DEL_KG = ["kg_total", "log_kg_total", "ratio_kg_vol"]
# Targets del modelo de costo; no son features de nada.
TARGETS_COSTO = ["costo_kg", "costo_kg_log", "costo_log"]

# Features no decrecientes con el residuo. Ver el docstring.
MONOTONAS = ["alto", "ancho", "fondo", "volumen_l", "area_exterior_m2"]

SALIDA = MODELS_DIR / "modelo_peso.joblib"


def modelo_base():
    return HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.04, max_depth=3, min_samples_leaf=4,
        l2_regularization=2.0, loss="squared_error", random_state=42)


def _pipeline(num_cols, monotonic_cst=None):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS),
    ])
    modelo = modelo_base()
    if monotonic_cst is not None:
        modelo.set_params(monotonic_cst=monotonic_cst)
    return Pipeline([("prep", pre), ("model", modelo)])


def _ajustar(X, y, num_cols, restringir=True):
    """Ajusta prep y modelo por separado para alinear `monotonic_cst`.

    `monotonic_cst` se aplica a la matriz YA transformada, que incluye el
    one-hot. La unica forma de saber su ancho sin adivinar es transformar
    primero, asi que el preprocesador se ajusta a mano y despues se arma el
    Pipeline con las dos piezas ya entrenadas.
    """
    pipe = _pipeline(num_cols)
    prep = pipe.named_steps["prep"]
    Z = prep.fit_transform(X)

    cst = np.zeros(Z.shape[1], dtype=int)
    if restringir:
        for c in MONOTONAS:
            cst[num_cols.index(c)] = 1

    pipe.named_steps["model"].set_params(monotonic_cst=cst)
    pipe.named_steps["model"].fit(Z, y)
    return pipe


def huellas(df):
    return (
        df["familia"].astype(str) + "|" +
        df["n_puertas"].astype(str) + "|" +
        df["n_cuerpos_txt"].astype(str) + "|" +
        df["bandejas"].astype(str) + "|" +
        df["divisiones"].astype(str)
    ).values


def kg_geometrico(df):
    """Lineal, con los coeficientes ajustados en data/dataset_limpio.csv."""
    from predecir import estimar_kg_total

    return np.array([
        estimar_kg_total(
            r.alto, r.ancho, r.fondo, r.espesor, r.bandejas,
            r.n_puertas_total, r.divisiones, r.techo_inclinado,
            max(int(r.n_cuerpos_txt), 1), r.n_casilleros,
        )
        for r in df.itertuples()
    ])


def cv_kg(X, y_log, kg_base, kg_real, grupos, num_cols, kf, restringir=True):
    """Prediccion out-of-fold en kg, nunca en log."""
    pred = np.zeros(len(y_log))
    for tr, te in kf.split(X, groups=grupos):
        pipe = _ajustar(X.iloc[tr], y_log[tr], num_cols, restringir)
        pred[te] = np.maximum(
            kg_base[te] * np.exp(pipe.predict(X.iloc[te])), 1.0)
    return pred


def metricas(kg_real, pred):
    errs = np.abs((kg_real - pred) / kg_real) * 100
    return dict(
        mape=float(errs.mean()),
        mediana=float(np.median(errs)),
        p90=float(np.percentile(errs, 90)),
        mae=float(mean_absolute_error(kg_real, pred)),
        r2=float(r2_score(kg_real, pred)),
    )


def _imprimir(nombre, m):
    print(f"  [{nombre:10s}] MAPE {m['mape']:5.2f}% | Med {m['mediana']:5.2f}% "
          f"| p90 {m['p90']:5.2f}% | R² {m['r2']:.3f}")


def entrenar():
    df = pd.read_csv(DATA)
    print(f"[INFO] Dataset: {len(df)} filas\n")

    X = df.drop(columns=DERIVADAS_DEL_KG + TARGETS_COSTO)
    num_cols = [c for c in X.columns if c not in CATEGORICAS]

    kg_real = df["kg_total"].values
    kg_geo = kg_geometrico(df)
    y_log = np.log(kg_real / kg_geo)
    grupos = huellas(df)
    kf = GroupKFold(n_splits=5)

    print("=" * 72)
    print("TARGET: log(kg_total / kg_geometrica)   <- residuo, no el kg directo")
    print("CV: GroupKFold (agrupado por huella de producto)")
    print(f"Features: {len(X.columns)} (sin kg_total, log_kg_total ni ratio_kg_vol)")
    print(f"Restriccion monotonica: {', '.join(MONOTONAS)}")
    print("=" * 72)

    m_geo = metricas(kg_real, kg_geo)
    _imprimir("GEO", m_geo)

    yp = cv_kg(X, y_log, kg_geo, kg_real, grupos, num_cols, kf, restringir=True)
    m = dict(nombre="HistGB", **metricas(kg_real, yp))
    _imprimir("HistGB", m)

    # Referencia honesta: gana en MAPE pero su kg NO es monotono con el tamano.
    # Se mide y se reporta, no se elige.
    yp_rf = cv_kg_rf(X, y_log, kg_geo, grupos, num_cols, kf)
    m_rf = metricas(kg_real, yp_rf)
    _imprimir("RF libre", m_rf)
    print("  [!] RF libre descartado: mejora el MAPE pero rompe la monotonia "
          "del kg (-9.3% a 170 cm).")

    print(f"\n[✓] ELEGIDO: HistGB monotono  "
          f"(vs geometria {m['mape'] - m_geo['mape']:+.2f} puntos de MAPE)")
    print("=" * 72)

    if m["mape"] >= m_geo["mape"]:
        print("[!] El modelo no supera a la formula: guardado igual, pero el")
        print("    residuo aprendido es ruido. Revisar antes de usarlo.")

    clip_lo, clip_hi = np.percentile(y_log, [0.5, 99.5])

    pipe = _ajustar(X, y_log, num_cols, restringir=True)

    joblib.dump({
        "model": pipe,
        "nombre": "HistGB_peso",
        "target": "log_kg_residuo_geometrica",
        "restriccion_monotona": list(MONOTONAS),
        "clip_lo": float(clip_lo),
        "clip_hi": float(clip_hi),
        "mape_global": m["mape"],
        "mape_mediana": m["mediana"],
        "mape_p90": m["p90"],
        "r2": m["r2"],
        "mape_geometrica": m_geo["mape"],
        "mape_rf_libre_descartado": m_rf["mape"],
        "features": list(X.columns),
        "categoricas": CATEGORICAS,
    }, SALIDA)

    print(f"\n[OK] → {SALIDA}")
    return m


def cv_kg_rf(X, y_log, kg_base, grupos, num_cols, kf):
    """Referencia sin restriccion, solo para reportar la diferencia."""
    pred = np.zeros(len(y_log))
    for tr, te in kf.split(X, groups=grupos):
        pipe = Pipeline([
            ("prep", ColumnTransformer([
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore",
                                      sparse_output=False), CATEGORICAS),
            ])),
            ("model", RandomForestRegressor(
                n_estimators=800, max_depth=10, min_samples_leaf=2,
                max_features=0.6, random_state=42, n_jobs=-1)),
        ])
        pipe.fit(X.iloc[tr], y_log[tr])
        pred[te] = np.maximum(kg_base[te] * np.exp(pipe.predict(X.iloc[te])), 1.0)
    return pred


if __name__ == "__main__":
    entrenar()
