"""Pruebas del contrato HTTP de la API FastAPI."""

from fastapi.testclient import TestClient

from api import app

cliente = TestClient(app)


def payload(**overrides):
    base = {
        "familia": "Lockers Oficina",
        "alto": 210,
        "ancho": 55,
        "fondo": 80,
        "espesor": 0.6,
        "kg_total": None,
        "cerradura": "Cerradura guantera",
        "base": "Zócalo",
        "tipo_puerta": "Puerta lisa",
        "numero_puertas": 5,
        "numero_puertas_casilleros": 0,
        "bandejas": 0,
        "techo_inclinado": 0,
        "producto_txt": "Locker 5 puertas",
        "cantidad": 2,
        "color": "Azul",
    }
    base.update(overrides)
    return base


def test_health_responde_ok():
    respuesta = cliente.get("/health")

    assert respuesta.status_code == 200
    assert respuesta.json()["status"] == "ok"


def test_predecir_acepta_el_contrato_de_16_campos():
    respuesta = cliente.post("/predecir", json=payload())

    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert datos["costo_fabricacion_unitario"] > 0
    assert datos["kg_total_usado"] > 0
    assert datos["kg_total_fuente"] in {"usuario", "modelo", "estimado", "historico"}
    assert datos["costo_fuente"] in {"modelo", "historico"}
    assert datos["modelo"]
    assert datos["cantidad"] == 2


def test_predecir_respeta_el_kg_enviado():
    respuesta = cliente.post("/predecir", json=payload(kg_total=55))

    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert datos["kg_total_fuente"] == "usuario"
    assert datos["kg_total_usado"] == 55.0


def test_predecir_rechaza_techo_fuera_de_rango():
    respuesta = cliente.post("/predecir", json=payload(techo_inclinado=99))

    assert respuesta.status_code == 422


def test_predecir_rechaza_dimension_invalida():
    respuesta = cliente.post("/predecir", json=payload(alto=-1))

    assert respuesta.status_code == 422


def test_predecir_rechaza_falta_de_cerradura():
    datos = payload()
    del datos["cerradura"]

    respuesta = cliente.post("/predecir", json=datos)

    assert respuesta.status_code == 422
