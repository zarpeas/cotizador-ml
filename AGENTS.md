# AGENTS.md — cotizador-ml

Furniture manufacturing-cost estimator: Excel sales history → cleaned CSV → trained models → FastAPI `/predecir`. There are no tests, CI, lint, or formatter configs; verification is the `__main__` smoke blocks listed below.

## Run it

From the repo root, using the **system** `python` (Anaconda 3.14.7):

```bash
python src/limpieza.py       # Excel -> data/dataset_limpio.csv (overwrites)
python src/entrenamiento.py  # CSV -> both .joblib artifacts (overwrites)
python src/predecir.py       # read-only sensitivity/smoke check
python src/api.py            # read-only sample predictions, no server
python -m uvicorn src.api:app --reload
# GET /health, GET /v1/models, POST /predecir
```

`python src/entrenamiento.py` chains `entrenamiento_peso.entrenar()`, so one command regenerates both artifacts. `python src/entrenamiento_peso.py` retrains only the weight model.

`GET /health` is the source of truth for the active models, MAPE, R², and feature lists.

## Environment traps

- `.venv/` contains only pip. Use system `python`; do not install into that venv.
- `requirements.txt` omits `fastapi`, `uvicorn`, and `pydantic`, and pins versions unlike the working interpreter (sklearn 1.5.1 pinned vs 1.9.1 installed, pandas 2.1.1 vs 3.1.1, numpy 1.26.4 vs 2.5.4). Do not reinstall to match the pins without checking.
- `README.md` and the tracked file named `requirements` are empty. There are no other instruction files.
- Every path is derived from `Path(__file__).resolve().parent.parent`, so the working directory does not matter.
- On Windows the `__main__` smoke blocks crash printing `→` under the default `cp1252` console. Run them with `PYTHONIOENCODING=utf-8`.

## Pipeline facts that are easy to miss

- Two artifacts are live: `models/modelo_costo_fabricacion.joblib` (cost) and `models/modelo_peso.joblib` (weight). `models/metricas.json` and the three `modelo_{costo_materiales,mano_de_obra,total}.joblib` files are stale leftovers from an earlier multi-target design; no current code reads them.
- `predecir.py` loads both artifacts at import time, so importing `api.py` fails immediately if the cost artifact is missing or incompatible. The weight artifact is optional: without it the inference falls back to the geometric formula. To retrain with a larger history: replace `data/DataSetVentasHistoricasv3.xlsx`, run `python src/limpieza.py` then `python src/entrenamiento.py`, and restart the API.
- The cost target is `log1p(costo_fabricacion / kg_total)`; predictions are `expm1(log_pred) * kg_total`. The weight target is the **residual** `log(kg_total / kg_geometrica)`, not `log1p(kg_total)`: trees do not extrapolate, so predicting kg directly loses monotonicity (24 kg at 80 cm and 24 kg at 400 cm). Changing features or kg semantics requires retraining both.
- Training drops `costo_kg`, `costo_kg_log`, `costo_log` and uses `GroupKFold` over a product fingerprint (familia | puertas | cuerpos | bandejas | divisiones), not a random split. Do not replace it with a plain train/test split.
- `DROP_COLOR = True`: `color` is excluded from the dataset, but the API's `Mueble` schema still accepts it and ignores it. **It is not laziness, it is measured**: the paint price is already inside the label (`costo_materiales = acero + Pintura + cerradura` and `costo_fabricacion = costo_materiales + Mano_de_obra`, both exact in 154 of 176 rows), so the colour only matters through `Pintura`, which the model already reproduces from the surface area. GroupKFold with colour as a feature gives 10.48 % vs 10.39 % without it (the median improves, 6.98 % vs 8.57 %, the mean does not). Adding it would also mean normalising 8 spellings and carrying three colours with 1-2 rows.
- `producto_txt` regex overrides `n_cuerpos` and `n_puertas` in both cleaning and prediction; set it deliberately when constructing test inputs.
- **`POST /predecir` contract is fixed to:** `familia, alto, ancho, fondo, espesor, kg_total, cerradura, base, tipo_puerta, numero_puertas, numero_puertas_casilleros, bandejas, techo_inclinado, producto_txt, cantidad, color`. `n_cuerpos` is derived from `producto_txt` ("N cuerpos"), never sent. `divisiones` is not part of the contract and defaults to 1; measured with GroupKFold that costs 0.03 MAPE points (10.36 % vs 10.39 %), so it stays out. `numero_puertas` means doors **per body** — the total is `numero_puertas × n_cuerpos`, matching how `limpieza.py` builds `n_puertas_total`. Legacy `n_puertas` / `n_casilleros` are accepted as Pydantic aliases so an older backend keeps working.
- `numero_puertas_casilleros` is accepted but has **zero effect**: all 173 dataset rows have `n_casilleros = 0`, `KG_POR_CASILLERO = 0` and v3 dropped the column. Sending 0, 5 or 20 returns the identical price.
- **Not sending `divisiones` cuts the catalog to 65 % of its reach.** Only pieces whose historical row has 1 division can be matched (113 of 173); the other 60 fall through to the model. Removing `divisiones` from the fingerprint would restore coverage but merge 22 groups whose costs differ by 11-18 % (worst: 250×110×70 with four costs from 311 597 to 372 113), so the field stays in the key and the loss is accepted.
- **kg resolution order: user → weight model → geometric formula.** A caller-supplied `kg_total > 0` wins. Otherwise `modelo_peso` runs and `GUARD_RATIO_PESO = 2.0` falls back to the formula if it deviates more than 2× from geometry. Check `kg_total_fuente` (`usuario` / `modelo` / `estimado` / `historico`).
- **cost resolution order: historical catalog → model.** The artifact carries `catalogo`, a dict built from the same CSV at training time: exact piece fingerprint → its real historical cost and kg. `clave_catalogo()` in `predecir.py` builds the fingerprint (family, lock, base, door type, dimensions, thickness, doors, bodies, pigeonholes, shelves, divisions, inclined roof and the `producto_txt` flags) after accent/case normalization. The lookup applies **only when the request carries no `kg_total`**: an explicit weight is new information, so the model decides. Check `costo_fuente` (`historico` / `modelo`). `/health` reports `catalogo_piezas` (150 unique of 173 rows).
- The geometric estimator is the **scale anchor** for the weight model: the model only learns a correction on top of it, so its coefficients must stay consistent with the kg in `dataset_limpio.csv`. They are fitted by non-negative least squares weighted by `1/kg` (R² 0.716, median error 9.2 %, MAPE 13.9 %): `K_ACERO_KG_POR_CM2_MM = 8.15477e-4` against 7.85e-4 for solid steel. If you change the dataset, refit them; if you change them, inference stops matching the training kg scale.
- **The weight model is monotone by construction.** `entrenamiento_peso.py` fits a `HistGradientBoostingRegressor` with `monotonic_cst` set on `alto, ancho, fondo, volumen_l, area_exterior_m2`. Constraining only the three dimensions is not enough: the tree drops the residual through a derived feature while rising through `alto`. Constraining `espesor` too costs 3.1 MAPE points (thicker pieces are cheaper per kg in the data), so it is excluded.
- An unconstrained RF scores better on weight MAPE (9.98 % vs 10.71 %) but is **discarded on purpose**: it produced a −9.3 % kg drop from 160 to 170 cm, so a taller locker quoted cheaper. The ratio is kept in the artifact as `mape_rf_libre_descartado`.

## Known landmines

- `api.py` checks `ESPESORES_VALIDOS` with a bare `pass`, so thickness is not actually validated. The API reports `version: 3.0.0` although the pipeline is v5.
- `Mueble.techo_inclinado` used to be bounded `le=1` while the history contains 0, 1, 2 and 3 (52 rows with 2): that rejected 63 of 173 real pieces with a 422. The bound is now `le=10`. Any new numeric field with a tight bound needs the same check against `dataset_limpio.csv` before shipping.
- `Mueble.usar_modelo_peso` is `bool | None` **on purpose**. With a plain `bool = False` default, Pydantic's `model_dump()` always sends the field and overrides `USAR_MODELO_PESO`. `None` means "module default".
- `Mueble.n_componentes` is deprecated and ignored: v3 has no such column and it is not derivable from the columns it does have (v2's values 8–31 match no sum of `Cabeza/base/costados/bandeja/division/trasera`). It stays in the schema only so the backend that still sends it does not break.
- Retraining is expensive (cost: 4 models × 5 folds, RF 800 trees with `n_jobs=-1`, XGB 600 trees, plus a 5-fold pass for each production MAPE; weight: 5 folds × 2 models) and overwrites the committed artifacts. Check `git status` before and after.
- `.gitignore` is UTF-16 LE with BOM, and `.pyc` files are already tracked despite its rules; regenerated `__pycache__` files appear as modified. Do not stage them.
- `costo_fabricacion_unitario` is a per-unit estimate; `cantidad` is echoed but does not scale the ML output. Quantity and markup rules belong to the Spring Boot backend.
- `cerradura` carries almost no signal and several inputs normalize to `Cerradura portacandado`, so changing it usually leaves the estimate unchanged.
- **The dataset writes `cerradura` five different ways** for two or three real locks (`Cerradura portacandado` 146, `Cerradura Guantera Estándar` 12, `Guantera estándar` 11, `Españoleta` 3, `Cerradura guantera` 3, `Cerradura Electonica` 1). `_bucket_cerradura()` in `predecir.py` collapses them to `portacandado` / `espanola` / `electronica` so the catalog fingerprint matches between the API vocabulary and the sheet. Without it the lookup never hits.
- **The catalog averages 21 fingerprint collisions** (e.g. rows 101/153 are the same piece entered twice with costs 31 996 and 35 835; a Storage 250×110×70 appears four times with four different kg). Collisions are genuine duplicates in the source data, and the catalog stores the mean. If a piece's cost ever looks "smoothed", that is why.
- The catalog is a memory of what was already quoted; it does not generalize. A piece that matches nothing falls through to the model, so a test record with one changed field (thickness 0.8 instead of 0.6) moves from 0 % to the model's ~10-30 % error. Never present a catalog hit as a model prediction.
- **The kg is the dominant error term.** With the real kg supplied the cost MAPE is 10.39 %; served without kg it is 16.25 % (weight model) or 18.91 % (formula). `/health` reports all three as `mape_global`, `mape_servicio_kg_modelo`, and `mape_servicio_kg_estimado`.
- The cost model is unconstrained, so the price is *not* perfectly monotone in size by construction; the current HistGB artifact passes the sweep `predecir.py` runs. `predecir.py` asserts no inversion exceeds 1 %. The weight model contributes zero inversions by construction.
- Current baseline is HistGB: cost MAPE 10.39 %, median 8.57 %, R² 0.848, `objetivo_cumplido: true`; weight MAPE 11.43 % vs 13.74 % for the formula. The winning family changes with the data (it has been HistGB and RF in the same week), so never hardcode it: read `/health`. Re-read `/health` after any retrain.
- **Never save the dataset with openpyxl.** 72 rows of `Costo fabricación` are Excel formulas, and `openpyxl.load_workbook` + `save` drops their cached values, which makes `read_excel` return NaN there: the dataset silently collapsed from 176 to 104 rows. Either edit the sheet by hand in Excel/LibreOffice, or patch only the affected `<c r="...">` nodes inside `xl/worksheets/sheet1.xml` with `zipfile`. Always re-check `shape` and the null count of `Costo fabricación` after editing the workbook.

## Dataset v3 (`data/DataSetVentasHistoricasv3.xlsx`, 176 raw rows → 173 after filters)

- **v3 is not v2 with more rows.** `limpieza.py` handles four differences: `base` in v3 is a 1/0 flag (the real category is `Tipo componente`, values `Patas`/`Zócalo`), `zocalo`/`Patas` are derived from it, `n_componentes` no longer exists, and `Cantidad casilleros` no longer exists (left at 0).
- Cost units are mixed: some rows are in thousands and some already in pesos. The existing `if costo_kg < 100: *= 1000` rule covers both. Do not "fix" it column-wide.
- Known data problems: `id 9` has `Alto = 1900 cm` (dropped by the `alto <= 300` filter), `ids 15 and 18` are identical except for `division`, `trasera` is constant 1, and `Cantidad Puertas` changed 0→1 for `ids 84-92`. `Pintura Color` is **no longer null** (8 colours, 176 rows) but is still dropped on purpose — see the `DROP_COLOR` bullet. The file is edited by hand and its row count has changed mid-session before; re-check `shape` after every `limpieza.py` run.
- The weight model underestimates the 48-door pigeonhole locker; the `__main__` block prints the three worst geometric errors instead of hiding them behind hand-picked anchors.
- **The workbook has been reshaped more than once mid-project.** It went 107 → 179 → 176 rows, and the three `Lockers Oficina` specials that used to be `ids 177-179` (the ones that cost 2-3× the median per kg and that no model could reproduce) were removed on the last pass. Some pieces therefore exist in the catalog of an older artifact but not in the current data. After any workbook change: re-run `limpieza.py`, retrain, and check `shape`, the null count of `Costo fabricación`, and `catalogo_piezas`.
- The geometric coefficients were re-checked after the last dataset change: refitting them by weighted NNLS moves the formula MAPE from 13.74 % to 13.79 %, i.e. it does not improve. Leave them unless the kg column itself changes scale.
