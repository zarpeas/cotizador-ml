"""
entrenamiento.py — Entrenamiento con GroupKFold (sin leakage).
Cambios v4:

"""
from pathlib import Path
import joblib, pandas as pd, numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA       = BASE_DIR / "data" / "dataset_limpio.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

CATEGORICAS = ["familia", "cerradura", "base", "tipo_puerta"]


def mape(y, yp):
    return float(np.mean(np.abs((y - yp) / np.clip(y, 1, None))) * 100)


def pipe(modelo, num_cols):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS),
    ])
    return Pipeline([("prep", pre), ("model", modelo)])


def modelos():
    return {
        "Ridge":  Ridge(alpha=5.0),
        "RF":     RandomForestRegressor(
                     n_estimators=800, max_depth=10, min_samples_leaf=2,
                     max_features=0.6, random_state=42, n_jobs=-1),
        "XGB":    XGBRegressor(
                     n_estimators=600, learning_rate=0.03, max_depth=3,
                     subsample=0.8, colsample_bytree=0.7,
                     reg_alpha=0.5, reg_lambda=2.0, min_child_weight=3,
                     objective="reg:squarederror", random_state=42),
        "HistGB": HistGradientBoostingRegressor(
                     max_iter=400, learning_rate=0.04, max_depth=3,
                     min_samples_leaf=3, l2_regularization=2.0,
                     loss="squared_error", random_state=42),
    }


def cv_predict(X, y_log, kg_total, grupos, modelo, num_cols, kf):
    suma_pred   = np.zeros(len(y_log))
    conteo_pred = np.zeros(len(y_log))
    for tr, te in kf.split(X, groups=grupos):
        p = pipe(modelo, num_cols)
        p.fit(X.iloc[tr], y_log[tr])
        suma_pred[te] += p.predict(X.iloc[te])
        conteo_pred[te] += 1
    ylog = suma_pred / np.maximum(conteo_pred, 1)
    return np.expm1(ylog) * kg_total


def cv_servicio(X, y_log, kg_servido, grupos, modelo, num_cols, kf):
    """MAPE tal como lo ve la API: el modelo se entrena con el kg real de la
    planilla, pero en produccion el kg no viene y se estima. Las features
    kg_total / log_kg_total / ratio_kg_vol tienen que reflejar el kg servido,
    no el real, o se mide un escenario que nunca ocurre.
    """
    suma_pred   = np.zeros(len(y_log))
    conteo_pred = np.zeros(len(y_log))
    for tr, te in kf.split(X, groups=grupos):
        Xte = X.iloc[te].copy()
        Xte["kg_total"]     = kg_servido[te]
        Xte["log_kg_total"] = np.log1p(kg_servido[te])
        Xte["ratio_kg_vol"] = kg_servido[te] / np.maximum(
            Xte["volumen_l"].values, 1e-9)
        p = pipe(modelo, num_cols)
        p.fit(X.iloc[tr], y_log[tr])
        suma_pred[te] += np.expm1(p.predict(Xte)) * kg_servido[te]
        conteo_pred[te] += 1
    return suma_pred / np.maximum(conteo_pred, 1)


def _kg_geometrico_del_dataset(df):
    """kg de la formula para cada fila, sin cargar artefactos de entrenamiento."""
    from predecir import estimar_kg_total

    return np.array([
        estimar_kg_total(r.alto, r.ancho, r.fondo, r.espesor, r.bandejas,
                         r.n_puertas_total, r.divisiones, r.techo_inclinado,
                         max(int(r.n_cuerpos_txt), 1), r.n_casilleros)
        for r in df.itertuples()])


def _catalogo(df):
    """Huella exacta -> costo y kg historicos.

    Es la capa de memoria del servicio: una pieza que ya se fabrico no se
    estima, se recuerda. Se construye desde el mismo CSV que entrena el modelo,
    asi que no puede desincronizarse.
    """
    from predecir import clave_catalogo

    acum = {}
    for r in df.itertuples():
        k = clave_catalogo(
            r.familia, r.cerradura, r.base, r.tipo_puerta,
            r.alto, r.ancho, r.fondo, r.espesor,
            max(int(r.n_cuerpos_txt), 1), r.n_puertas_total, r.n_casilleros,
            r.bandejas, r.divisiones, r.techo_inclinado,
            r.tiene_ruedas, r.tiene_ventilacion, r.tiene_malla_txt,
            r.sin_puerta_txt,
        )
        costo = float(r.costo_kg * r.kg_total)
        acum.setdefault(k, []).append((costo, float(r.kg_total)))

    catalogo, choques = {}, 0
    for k, vals in acum.items():
        costos = [c for c, _ in vals]
        if len(vals) > 1 and max(costos) - min(costos) > 1.0:
            choques += 1
        catalogo[k] = {
            "costo": float(np.mean(costos)),
            "kg":    float(np.mean([g for _, g in vals])),
        }
    return catalogo, choques


def entrenar():
    df = pd.read_csv(DATA)
    print(f"[INFO] Dataset: {len(df)} filas\n")

    DROP = ["costo_kg", "costo_kg_log", "costo_log"]
    X = df.drop(columns=DROP)
    num_cols = [c for c in X.columns if c not in CATEGORICAS]

    y_log    = df["costo_kg_log"].values
    kg_total = df["kg_total"].values
    y_real   = np.expm1(y_log) * kg_total

   
    grupos = (
        df["familia"].astype(str) + "|" +
        df["n_puertas"].astype(str) + "|" +
        df["n_cuerpos_txt"].astype(str) + "|" +
        df["bandejas"].astype(str) + "|" +
        df["divisiones"].astype(str)
    ).values

    kf = GroupKFold(n_splits=5)
    resultados = []

    print("=" * 72)
    print("TARGET: log(costo/kg_total) → × kg_total")
    print("CV: GroupKFold (agrupado por huella de producto)")
    print("=" * 72)
    for nombre, m in modelos().items():
        try:
            yp = cv_predict(X, y_log, kg_total, grupos, m, num_cols, kf)
            errs = np.abs((y_real - yp) / y_real) * 100
            r = dict(
                nombre=nombre, modelo=m, yp=yp,
                mape=float(errs.mean()),
                mediana=float(np.median(errs)),
                trim90=float(np.percentile(errs, 90)),
                mae=float(mean_absolute_error(y_real, yp)),
                r2=float(r2_score(y_real, yp)),
            )
            print(f"  [{nombre:8s}] MAPE {r['mape']:5.2f}% | Med {r['mediana']:5.2f}% "
                  f"| trim90 {r['trim90']:5.2f}% | R² {r['r2']:.3f}")
            resultados.append(r)
        except Exception as e:
            print(f"  [{nombre}] ERROR: {e}")

    if not resultados:
        raise RuntimeError("Ningún modelo entrenó correctamente.")

    pesos = np.array([1.0 / (r["mape"] ** 2) for r in resultados])
    pesos /= pesos.sum()
    yp_ens = np.zeros(len(y_real))
    for r, w in zip(resultados, pesos):
        yp_ens += w * r["yp"]
    errs = np.abs((y_real - yp_ens) / y_real) * 100
    r_ens = dict(
        nombre="ENS", modelo=None, yp=yp_ens,
        mape=float(errs.mean()), mediana=float(np.median(errs)),
        trim90=float(np.percentile(errs, 90)),
        mae=float(mean_absolute_error(y_real, yp_ens)),
        r2=float(r2_score(y_real, yp_ens)),
    )
    print(f"  [ENS_pond] MAPE {r_ens['mape']:5.2f}% | Med {r_ens['mediana']:5.2f}% "
          f"| trim90 {r_ens['trim90']:5.2f}% | R² {r_ens['r2']:.3f}")
    resultados.append(r_ens)

    mejor = min(resultados, key=lambda r: r["mape"])
    print(f"\n[✓] GANADOR: {mejor['nombre']}")
    print(f"    MAPE {mejor['mape']:.2f}% | Mediana {mejor['mediana']:.2f}% "
          f"| R² {mejor['r2']:.3f}")
    print("=" * 72)

    # MAPE honesto de produccion: cuando la API no recibe kg, lo estima. Ese
    # error se propaga al costo y es el numero que hay que reportar, no el de
    # la CV con kg real. Se miden las dos fuentes posibles de kg, porque el
    # default (modelo) y el fallback (formula) dan numeros distintos.
    mape_servicio = None
    mape_servicio_modelo = None
    if mejor["modelo"] is not None:
        kg_geo = _kg_geometrico_del_dataset(df)
        yp_serv = cv_servicio(X, y_log, kg_geo, grupos, mejor["modelo"],
                              num_cols, kf)
        mape_servicio = float(
            np.abs((y_real - yp_serv) / y_real).mean() * 100)
        print(f"\n[servicio] kg geometria (fallback): MAPE {mape_servicio:.2f}%  "
              f"({mape_servicio - mejor['mape']:+.2f} vs con kg real)")

        try:
            from entrenamiento_peso import cv_kg, kg_geometrico
            import entrenamiento_peso as EP
            Xp = df.drop(columns=EP.DERIVADAS_DEL_KG + EP.TARGETS_COSTO)
            num_p = [c for c in Xp.columns if c not in CATEGORICAS]
            kg_real = df["kg_total"].values
            y_res = np.log(kg_real / kg_geometrico(df))
            kg_peso = cv_kg(Xp, y_res, kg_geo, kg_real, grupos, num_p, kf)
            yp_serv2 = cv_servicio(X, y_log, kg_peso, grupos, mejor["modelo"],
                                   num_cols, kf)
            mape_servicio_modelo = float(
                np.abs((y_real - yp_serv2) / y_real).mean() * 100)
            print(f"[servicio] kg del modelo (default):  MAPE "
                  f"{mape_servicio_modelo:.2f}%  "
                  f"({mape_servicio_modelo - mejor['mape']:+.2f} vs con kg real)")
        except Exception as e:      # noqa: BLE001 - el modelo de peso es opcional
            print(f"[!] no se pudo medir el MAPE con el modelo de peso: {e}")

    tmp = X.copy()
    tmp["real"], tmp["pred"] = y_real, mejor["yp"]
    tmp["err"] = np.abs((tmp.real - tmp.pred) / tmp.real) * 100
    print("\nTop-5 peores:")
    for idx, row in tmp.nlargest(5, "err").iterrows():
        print(f"  idx={idx:3d}  kg={row.kg_total:7.1f}  "
              f"real=${row.real:>9,.0f}  pred=${row.pred:>9,.0f}  err={row.err:5.1f}%")

    y_log_full = df["costo_kg_log"].values
    clip_lo, clip_hi = np.percentile(y_log_full, [0.5, 99.5])

    if mejor["modelo"] is None:
        pipes = []
        for r, w in zip(resultados[:-1], pesos):
            p = pipe(r["modelo"], num_cols); p.fit(X, y_log_full)
            pipes.append((p, float(w)))
        artefacto = {"ensemble_weighted": pipes}
    else:
        p = pipe(mejor["modelo"], num_cols); p.fit(X, y_log_full)
        artefacto = p

    objetivo = mejor["mape"] <= 15 and mejor["mediana"] <= 15

    catalogo, choques = _catalogo(df)
    print(f"\n[catalogo] {len(catalogo)} piezas unicas de {len(df)} filas"
          f"  (choques con costos distintos: {choques})")

    joblib.dump({
        "model": artefacto,
        "nombre": mejor["nombre"],
        "target": "costo_kg_log",
        "es_ensemble": mejor["modelo"] is None,
        "clip_lo": float(clip_lo),
        "clip_hi": float(clip_hi),
        "mape_global": mejor["mape"],
        "mape_mediana": mejor["mediana"],
        "mape_trimmed_90": mejor["trim90"],
        "r2": mejor["r2"],
        "mape_servicio_kg_estimado": mape_servicio,
        "mape_servicio_kg_modelo": mape_servicio_modelo,
        "catalogo": catalogo,
        "catalogo_piezas": len(catalogo),
        "objetivo_cumplido": bool(objetivo),
        "features": list(X.columns),
        "categoricas": CATEGORICAS,
    }, MODELS_DIR / "modelo_costo_fabricacion.joblib")

    print(f"\n[{'✓' if objetivo else '!'}] Objetivo MAPE ≤15%: {'CUMPLIDO' if objetivo else 'NO'}")
    print(f"[OK] → {MODELS_DIR}")


if __name__ == "__main__":
    entrenar()

    # El modelo de peso se entrena despues y aparte: depende de
    # estimar_kg_total (la formula es su ancla) y predecir.py carga los dos
    # artefactos al importarse. Un solo comando regenera ambos.
    from entrenamiento_peso import entrenar as entrenar_peso

    print("\n" + "=" * 72)
    print("MODELO DE PESO (kg_total)")
    print("=" * 72)
    entrenar_peso()