"""
api.py — API FastAPI del cotizador ML.

"""
from pathlib import Path
import sys
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


sys.path.insert(0, str(Path(__file__).resolve().parent))

from predecir import predecir, ARTEFACTO  # noqa: E402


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
   
    familia:         str
    alto:            float = Field(..., gt=0, le=400)
    ancho:           float = Field(..., gt=0, le=400)
    fondo:           float = Field(..., gt=0, le=200)
    espesor:         float = Field(..., gt=0)

    kg_total:        float | None = None
    cerradura:       str
    base:            str = "Zócalo"
    tipo_puerta:     str = "Puerta lisa"

    n_puertas:       int = Field(0, ge=0, le=100)
    n_cuerpos:       int = Field(1, ge=1, le=20)
    n_casilleros:    int = Field(0, ge=0, le=200)
    bandejas:        int = Field(0, ge=0, le=50)
    divisiones:      int = Field(1, ge=0, le=20)
    techo_inclinado: int = Field(0, ge=0, le=1)

    producto_txt:    str = ""
    n_componentes:   float = 10.0
    cantidad:        int = Field(1, ge=1)
    color:           str = "Gris Eco"


class Prediccion(BaseModel):
    costo_fabricacion_unitario: float
    costo_kg_predicho:          float
    kg_total_usado:             float
    kg_total_fuente:            str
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
    return {
        "models": [
            {
                "id":       ARTEFACTO["nombre"],
                "target":   ARTEFACTO["target"],
                "mape":     round(ARTEFACTO["mape_global"], 2),
                "r2":       round(ARTEFACTO.get("r2", 0), 4),
                "features": ARTEFACTO["features"],
            }
        ]
    }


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
        "features":         ARTEFACTO["features"],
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
        ("Locker SIN kg (estimado)", 36755,
         dict(familia="Locker", alto=176, ancho=40, fondo=60,
              espesor=0.6, cerradura="Cerradura estándar",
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
                  f"[kg={p['kg_total_usado']} ({p['kg_total_fuente']})]")
        except Exception as e:
            print(f"{nombre}: ERROR {e}")

    if errs:
        print(f"\nMAPE muestra: {sum(errs)/len(errs):.2f}%")