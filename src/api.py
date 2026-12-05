"""
api.py — API FastAPI del cotizador ML.

Expone el modelo de costo de fabricacion. El kg puede venir del backend
(kg_total), estimarse con el modelo de peso o con la formula geometrica.
GET /health es la fuente de verdad de metricas y features.
"""
from pathlib import Path
import sys
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, AliasChoices


sys.path.insert(0, str(Path(__file__).resolve().parent))

from predecir import predecir, ARTEFACTO, ARTEFACTO_PESO, USAR_MODELO_PESO  # noqa: E402


app = FastAPI(title="Cotizador ML API v3", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


ESPESORES_VALIDOS = {0.6, 0.63, 0.65, 0.67, 0.68, 0.7, 0.8,
                     0.83, 1.0, 1.02, 1.2, 1.5, 1.9, 2.0}


class Mueble(BaseModel):
    """Contrato de entrada del modelo.

    `n_cuerpos` y `divisiones` no se piden: los cuerpos se deducen de
    `producto_txt` (igual que en `limpieza.py`) y las divisiones caen en su
    default, que medido con GroupKFold cuesta 0.03 puntos de MAPE.
    """

    familia:         str
    alto:            float = Field(..., gt=0, le=400)
    ancho:           float = Field(..., gt=0, le=400)
    fondo:           float = Field(..., gt=0, le=200)
    espesor:         float = Field(..., gt=0)

    kg_total:        float | None = None
    cerradura:       str
    base:            str = "Zócalo"
    tipo_puerta:     str = "Puerta lisa"

    # `numero_puertas` son las puertas POR CUERPO: el total sale de
    # numero_puertas x cuerpos, y los cuerpos vienen del producto_txt. Los
    # nombres viejos se aceptan como alias para no romper al backend actual.
    numero_puertas: int = Field(0, ge=0, le=100,
                                validation_alias=AliasChoices(
                                    "numero_puertas", "n_puertas"))
    numero_puertas_casilleros: int = Field(0, ge=0, le=200,
                                           validation_alias=AliasChoices(
                                               "numero_puertas_casilleros",
                                               "n_casilleros"))
    bandejas:        int = Field(0, ge=0, le=50)
    # El historico trae 0, 1, 2 y 3 (52 filas con 2, una con 3): limitarlo a 1
    # rechazaba 63 de 173 piezas reales con un 422.
    techo_inclinado: int = Field(0, ge=0, le=10)

    producto_txt:    str = ""
    cantidad:        int = Field(1, ge=1)
    color:           str = "Gris Eco"


class Prediccion(BaseModel):
    cantidad:                   int
    costo_fabricacion_unitario: float
    costo_kg_predicho:          float
    kg_total_usado:             float
    kg_total_fuente:            str
    costo_fuente:               str
    mape_esperado_pct:          float
    mape_mediana_pct:           float
    modelo:                     str
    confianza_r2:               float


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Evita el 404 en la consola cuando el navegador pide el icono."""
    return Response(status_code=204)


@app.get("/v1/models")
def listar_modelos():
    """Devuelve la info del modelo para que el frontend no de 404."""
    modelos = [
        {
            "id":       ARTEFACTO["nombre"],
            "target":   ARTEFACTO["target"],
            "mape":     round(ARTEFACTO["mape_global"], 2),
            "r2":       round(ARTEFACTO.get("r2", 0), 4),
            "features": ARTEFACTO["features"],
        }
    ]
    if ARTEFACTO_PESO is not None:
        modelos.append({
            "id":       ARTEFACTO_PESO["nombre"],
            "target":   ARTEFACTO_PESO["target"],
            "mape":     round(ARTEFACTO_PESO["mape_global"], 2),
            "r2":       round(ARTEFACTO_PESO["r2"], 4),
            "features": ARTEFACTO_PESO["features"],
        })
    return {"models": modelos}


@app.get("/health")
def health():
    return {
        "status":           "ok",
        "version":          "3.0.0",
        "modelo":           ARTEFACTO["nombre"],
        "target":           ARTEFACTO["target"],
        "es_ensemble":      ARTEFACTO.get("es_ensemble", False),
        "mape_global":      round(ARTEFACTO["mape_global"], 2),
        "mape_mediana":     round(ARTEFACTO["mape_mediana"], 2),
        "mape_trimmed_90":  round(ARTEFACTO.get("mape_trimmed_90", 0), 2),
        "r2":               round(ARTEFACTO.get("r2", 0), 4),
        "objetivo_cumplido": ARTEFACTO.get("objetivo_cumplido", False),
        # MAPE tal como lo vive la API cuando el backend NO manda kg. Se
        # reportan las dos fuentes de kg porque dan numeros distintos.
        "mape_servicio_kg_modelo":  ARTEFACTO.get("mape_servicio_kg_modelo"),
        "mape_servicio_kg_estimado": ARTEFACTO.get("mape_servicio_kg_estimado"),
        "features":         ARTEFACTO["features"],
        "modelo_peso":      ARTEFACTO_PESO["nombre"] if ARTEFACTO_PESO else None,
        "mape_peso":        round(ARTEFACTO_PESO["mape_global"], 2) if ARTEFACTO_PESO else None,
        "mape_peso_geometrica": (round(ARTEFACTO_PESO["mape_geometrica"], 2)
                                 if ARTEFACTO_PESO else None),
        "kg_por_defecto":   "modelo" if USAR_MODELO_PESO else "geometrica",
        # Piezas ya fabricadas que el servicio recuerda sin pasar por el modelo.
        "catalogo_piezas":  ARTEFACTO.get("catalogo_piezas"),
    }


@app.post("/predecir", response_model=Prediccion)
def endpoint_predecir(m: Mueble):
    if round(m.espesor, 2) not in ESPESORES_VALIDOS:
        
        pass
    try:
        r = predecir(m.model_dump())
        return Prediccion(**r)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    print(f"[INFO] Modelo cargado: {ARTEFACTO['nombre']}")
    print(f"[INFO] MAPE:  {ARTEFACTO['mape_global']:.2f}%  "
          f"| Mediana: {ARTEFACTO['mape_mediana']:.2f}%  "
          f"| R²: {ARTEFACTO.get('r2', 0):.3f}\n")

    pruebas = [
        ("Ropero 210×100×60", 86992,
         dict(familia="Locker", alto=210, ancho=100, fondo=60,
              espesor=0.6, kg_total=53.39, cerradura="Cerradura estándar",
              base="Zócalo", techo_inclinado=1, n_puertas=1,
              tipo_puerta="Puerta lisa", bandejas=3, divisiones=1,
              producto_txt="Lockers Ropero")),
        ("Locker 1c 2p", 36755,
         dict(familia="Locker", alto=176, ancho=40, fondo=60,
              espesor=0.6, kg_total=20.26, cerradura="Cerradura estándar",
              base="Patas", techo_inclinado=0, n_puertas=2,
              tipo_puerta="Puerta lisa", bandejas=2, divisiones=1,
              producto_txt="Locker 1 cuerpo 2 puertas")),
        ("Locker 5c 15p", 153829,
         dict(familia="Locker", alto=176, ancho=150, fondo=60,
              espesor=0.6, kg_total=75.7, cerradura="Cerradura estándar",
              base="Patas", techo_inclinado=0, n_puertas=15,
              tipo_puerta="Puerta lisa", bandejas=2, divisiones=1,
              producto_txt="Lockers 5 cuerpos 15 puertas")),
        ("Locker SIN kg, pieza nueva (modelo)", 36755,
         dict(familia="Locker", alto=176, ancho=40, fondo=60,
              espesor=0.7, cerradura="Cerradura estándar",
              base="Patas", techo_inclinado=0, n_puertas=2,
              tipo_puerta="Puerta lisa", bandejas=2, divisiones=1,
              producto_txt="Locker 1 cuerpo 2 puertas")),
    ]

    errs = []
    for nombre, real, mueble in pruebas:
        try:
            p = predecir(mueble)
            err = abs(p["costo_fabricacion_unitario"] - real) / real * 100
            errs.append(err)
            print(f"{nombre}")
            print(f"  → pred ${p['costo_fabricacion_unitario']:,.0f}  "
                  f"(real ${real:,})  err {err:.1f}%  "
                  f"[kg={p['kg_total_usado']} ({p['kg_total_fuente']}), "
                  f"costo={p['costo_fuente']}]")
        except Exception as e:
            print(f"{nombre}: ERROR {e}")

    if errs:
        print(f"\nMAPE muestra: {sum(errs)/len(errs):.2f}%")

    if ARTEFACTO_PESO is not None:
        sin_kg = pruebas[3][2]
        for etiqueta, extra in (("modelo de peso (default)", {}),
                                ("formula geometrica",
                                 {"usar_modelo_peso": False})):
            p = predecir({**sin_kg, **extra})
            print(f"\n[compara] {etiqueta:24s} kg={p['kg_total_usado']:7.2f}  "
                  f"costo ${p['costo_fabricacion_unitario']:,.0f}")

    # [CHECK] capa de memoria: la pieza exacta del historico devuelve el costo
    # real sin pasar por el modelo; una variante nueva cae al modelo.
    historica = dict(familia="Locker", alto=176, ancho=40, fondo=60,
                     espesor=0.6, cerradura="Cerradura estándar", base="Patas",
                     techo_inclinado=0, n_puertas=2, tipo_puerta="Puerta lisa",
                     bandejas=2, divisiones=1,
                     producto_txt="Locker 1 cuerpo 2 puertas")
    nueva = {**historica, "espesor": 0.7}
    ph, pn = predecir(historica), predecir(nueva)
    print(f"\n[CHECK] catalogo ({ARTEFACTO.get('catalogo_piezas', 0)} piezas)")
    print(f"  pieza del historico:   ${ph['costo_fabricacion_unitario']:>9,.0f}  "
          f"fuente={ph['costo_fuente']}")
    print(f"  pieza nueva (esp 0.7): ${pn['costo_fabricacion_unitario']:>9,.0f}  "
          f"fuente={pn['costo_fuente']}")
    ok_cat = (ph["costo_fuente"] == "historico"
              and abs(ph["costo_fabricacion_unitario"] - 36755) < 1
              and pn["costo_fuente"] == "modelo")
    print(f"[CHECK] catalogo con respaldo al modelo  "
          f"{'✓ OK' if ok_cat else '✗ FALLA'}")