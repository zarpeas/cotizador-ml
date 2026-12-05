"""Pruebas de la lógica de predicción (sin levantar el servidor)."""

import predecir as P


def mueble(**overrides):
    base = dict(
        familia="Lockers Oficina",
        alto=210,
        ancho=55,
        fondo=80,
        espesor=0.6,
        kg_total=None,
        cerradura="Cerradura guantera",
        base="Zócalo",
        tipo_puerta="Puerta lisa",
        numero_puertas=5,
        numero_puertas_casilleros=0,
        bandejas=0,
        techo_inclinado=0,
        producto_txt="Locker 5 puertas",
        cantidad=1,
        color="Gris Eco",
    )
    base.update(overrides)
    return base


def test_kg_del_usuario_tiene_prioridad(monkeypatch):
    monkeypatch.setitem(P.ARTEFACTO, "catalogo", {})

    resultado = P.predecir(mueble(kg_total=50))

    assert resultado["kg_total_fuente"] == "usuario"
    assert resultado["kg_total_usado"] == 50.0
    assert resultado["costo_fabricacion_unitario"] > 0


def test_sin_kg_usa_el_modelo_o_la_geometria(monkeypatch):
    monkeypatch.setitem(P.ARTEFACTO, "catalogo", {})

    resultado = P.predecir(mueble())

    assert resultado["kg_total_fuente"] in {"modelo", "estimado"}
    assert resultado["kg_total_usado"] > 0
    assert resultado["costo_fabricacion_unitario"] > 0
    assert resultado["modelo"]
    assert "confianza_r2" in resultado


def test_el_catalogo_devuelve_el_costo_historico(monkeypatch):
    clave = (
        "lockers oficina", "portacandado", "zocalo", "puerta lisa",
        210.0, 55.0, 80.0, 0.6, 1, 5, 0, 0, 1, 0, 0, 0, 0, 0,
    )
    monkeypatch.setitem(P.ARTEFACTO, "catalogo", {clave: {"costo": 262235.0, "kg": 45.5}})

    resultado = P.predecir(mueble())

    assert resultado["costo_fuente"] == "historico"
    assert resultado["kg_total_fuente"] == "historico"
    assert resultado["costo_fabricacion_unitario"] == 262235.0
    assert resultado["kg_total_usado"] == 45.5


def test_el_texto_manda_sobre_los_campos_de_conteo(monkeypatch):
    # La clave describe 3 cuerpos x 9 puertas = 27 puertas totales.
    clave = (
        "lockers oficina", "portacandado", "zocalo", "puerta lisa",
        210.0, 55.0, 80.0, 0.6, 3, 27, 0, 0, 1, 0, 0, 0, 0, 0,
    )
    monkeypatch.setitem(P.ARTEFACTO, "catalogo", {clave: {"costo": 111111.0, "kg": 50.0}})

    resultado = P.predecir(
        mueble(numero_puertas=2, producto_txt="Lockers 3 cuerpos 9 puertas")
    )

    assert resultado["costo_fuente"] == "historico"
    assert resultado["costo_fabricacion_unitario"] == 111111.0


def test_el_peso_crece_con_el_tamano(monkeypatch):
    monkeypatch.setitem(P.ARTEFACTO, "catalogo", {})
    monkeypatch.setattr(P, "USAR_MODELO_PESO", False)

    chico = P.predecir(mueble(alto=150, ancho=70, fondo=50))
    grande = P.predecir(mueble(alto=240, ancho=70, fondo=50))

    assert grande["kg_total_usado"] > chico["kg_total_usado"]


def test_sin_puerta_toma_los_casilleros(monkeypatch):
    monkeypatch.setitem(P.ARTEFACTO, "catalogo", {})

    resultado = P.predecir(
        mueble(
            tipo_puerta="Sin puerta",
            numero_puertas=0,
            numero_puertas_casilleros=3,
            producto_txt="Locker 3 cuerpos (sin puerta)",
        )
    )

    assert resultado["kg_total_usado"] > 0
    assert resultado["costo_fabricacion_unitario"] > 0
