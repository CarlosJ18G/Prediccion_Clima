# Contexto refinado para el agente IA — Proyecto: Predicción del clima en Medellín (LSTM)

Este documento es un prompt/refinamiento pensado para que un agente IA (o tú) implemente un proyecto reproducible y pedagógico de predicción meteorológica para Medellín (Colombia) usando redes recurrentes (LSTM) y variantes.

Resumen rápido
- Propósito: Enseñar y producir un proyecto completo (notebooks, scripts modulares, API) para predecir variables meteorológicas (mínimo: temperatura, humedad, precipitación) en Medellín usando LSTM y variantes.
- Público objetivo: Científicos de datos y desarrolladores que quieren un proyecto de portafolio reproducible y explicado paso a paso.
- Referencia técnica: usar como guía el notebook `16_nlp_with_rnns_and_attention.ipynb` de Aurélien Géron (handson-ml3) para la arquitectura y explicación de RNN/Attention.

Contrato (inputs / outputs / criterios de éxito)
- Inputs: coordenadas de Medellín (lat=6.2442, lon=-75.5812), claves de API (Meteostat y/o OpenWeather), parámetros de ventana (lookback, horizon), datos crudos históricos.
- Outputs: notebooks pedagógicos, scripts en `src/`, modelos entrenados guardados en `models/`, transformadores (scalers) persistidos, API funcional (FastAPI) con endpoint `/predict` que devuelva pronósticos.
- Criterios de éxito: notebook 01 con datos y EDA listo; scripts `data.py`, `windows.py`, `model.py` presentes; `requirements.txt` y `README.md` con instrucciones reproducibles; primer modelo LSTM entrenado y evaluado en test con métricas (MAE, RMSE, R²) documentadas.

Entregables esperados (primera iteración)
- Notebooks:
	- `notebooks/01_data_ingest_and_eda.ipynb` — ingestión (Meteostat/OpenWeather), limpieza, EDA y dataset limpio guardado en `data/processed/`.
	- `notebooks/02_preprocessing_and_windows.ipynb` — imputación, features temporales, escalado persistente, creación de ventanas (tf.data).
	- `notebooks/03_modeling_lstm.ipynb` — baseline (persistencia), LSTM simple y apilado, entrenamiento y evaluación.
	- `notebooks/04_experiments_gru_cnn_attention.ipynb` — GRU, CNN-LSTM, LSTM+Attention y comparación.
- Código (`src/`): `data.py`, `features.py`, `windows.py`, `model.py`, `train.py`, `predict.py`, `api.py` (FastAPI example).
- Artefactos: `requirements.txt`, `README.md`, `models/` (SavedModel/TF), `data/raw/`, `data/processed/` (CSV/Parquet), `eda_summary.parquet`.

Estructura mínima del repositorio

medellin-weather-lstm/
├─ notebooks/
├─ src/
├─ data/
│  ├─ raw/
	└─ processed/
├─ models/
├─ requirements.txt
└─ README.md

Puntos clave técnicos y decisiones (por qué y cómo)
- Fuentes de datos: Priorizar Meteostat (paquete Python y/o JSON API) para históricos; usar OpenWeather One Call como respaldo para variables faltantes, datos actuales y forecasts. Mostrar cómo registrar y gestionar API keys, y cómo cachear respuestas para respetar rate limits.
- Zona geográfica: usar lat=6.2442, lon=-75.5812 y mostrar cómo localizar estaciones cercanas con `meteostat.Stations.nearby`.
- Frecuencia/Resolución: preferir frecuencia horaria si está disponible. Reindexar la serie temporal para cubrir huecos y convertir a UTC.
- Guardado: datos crudos en `data/raw/` (parquet/csv). Procesados y versionados en `data/processed/` con fecha/hash.

Preprocesamiento y ventanas
- Imputación: discutir opciones (ffill, interpolation, model-based). Recomendar: mezcla pragmática — ffill para breves gaps, interpolación para variables continuas cuando procede, y model-based si gaps largos.
- Escalado: usar `StandardScaler` o `RobustScaler` y persistir el objeto (`joblib` o `tf.saved_model`).
- Features: time features (hour, dayofweek, month), representaciones cíclicas sin/cos, lags, rolling means/std, y variables exógenas si se obtienen (viento, precipitación).
- Ventanas: implementar función parametrizable (lookback, horizon, stride, batch_size) y una versión eficiente con `tf.data.Dataset`.
- División temporal: evitar shuffling que provoque fugas; split cronológico (ej. 70/15/15 o fechas fijas).

Modelado y entrenamiento
- Baseline: persistencia (t=y_t) y error como referencia.
- Modelos: LSTM simple, stacked LSTM, Bidirectional (si procede), GRU, CNN-LSTM, LSTM+Attention. Implementar una factory en `model.py` usando TF Functional API.
- Callbacks: `EarlyStopping` (restore_best_weights=True), `ModelCheckpoint`, `ReduceLROnPlateau`, `TensorBoard`.
- Hiperparámetros iniciales propuestos: lookback=72, horizon=24, batch_size=64, epochs=100, units=[64,128], dropout=0.2, lr=1e-3.
- Búsqueda: ejemplo de `KerasTuner` o `RandomSearch` (al menos 10 configuraciones) y script reproducible `train.py` con argumentos CLI.

Evaluación y métricas
- Métricas: MAE, RMSE, R² (implementación compatible con series temporales). Documentar interpretación.
- Visualizaciones: curvas de pérdida, predicción vs real (varias ventanas), residuales, error por hora/día/mes, heatmaps.
- Predicción multi-step: explicar y ofrecer dos estrategias: direct (modelos por paso) vs iterative (usar predicciones como entradas). Implementar pipeline para ambas y discutir trade-offs.

Producción y API
- Serialización: guardar modelo en formato `SavedModel` y scaler con `joblib` o integrarlo como parte del SavedModel (recomendado para reproducibilidad).
- FastAPI: `api.py` con endpoints mínimos `GET /health`, `POST /predict` (acepta últimos lookback o obtiene datos actuales desde OpenWeather), y opcional `POST /retrain` protegido.

Visualizaciones y portafolio
- Usar Matplotlib para reproducibilidad; ofrecer ejemplos con Plotly para interacción en portafolio. Exportar figuras como PNG/SVG.

Reproducibilidad y buenas prácticas
- Fijar seeds (numpy, tensorflow, python random) y documentar límites del determinismo en GPU.
- Versionado de datos: guardar metadatos (fecha descarga, hash) para cada dataset procesado.
- `requirements.txt` con versiones fijadas.

Pruebas y CI
- Tests unitarios básicos para `src/windows.py` y `src/data.py`.
- Ejemplo de workflow de GitHub Actions para ejecutar tests y linter (opcional en primera iteración).

Riesgos, limitaciones y sugerencias de investigación
- Riesgos: disponibilidad/densidad de estaciones, missing data, microclima local (valles), y cambios de sensor.
- Extensiones: integración con calidad del aire, ENSO index, datos satelitales, modelos probabilísticos, Transformers (TFT/Informer).

Plan de experiments inicial (6, con prioridad)
1. Baseline + LSTM simple (prioridad alta) — validar pipeline y métrica MAE.
2. Stacked LSTM vs GRU (prioridad media) — comparar calidad computacional vs precisión.
3. CNN-LSTM para capturar patrones locales (prioridad media).
4. LSTM + Attention (prioridad alta) — evaluar mejora en multi-step.
5. KerasTuner random search (10–20 trials) para optimización (prioridad media).
6. Ablation (sin features temporales y sin rolling) para medir impacto de features (prioridad baja).

Solicitudes específicas del proyecto (resumidas)
- Usar Meteostat como fuente primaria y OpenWeather como fallback/actual.
- Guardar crudos en `data/raw/` y procesados en `data/processed/`.
- Proveer notebooks pedagógicos y scripts modulares listos para producción.

Formato final y petición a la IA/operador
- Al generar notebooks o scripts, incluir una celda final que exporte el notebook a `.ipynb` (listo para descarga) y genere un ZIP del repositorio con la estructura completa.
- Entregar además un checklist con entregables completados y pendientes, y un resumen técnico (1 página) con la arquitectura recomendada y razones.

Referencias y recursos
- Meteostat: https://dev.meteostat.net — `meteostat` Python package (Hourly, Stations.nearby)
- OpenWeather One Call API: https://openweathermap.org/api/one-call-api
- Aurélien Géron — handson-ml3 (notebook RNN & Attention)

Notas finales
- Asume por defecto coordenadas `lat=6.2442, lon=-75.5812` salvo que se indique otra área de interés.
- Si falta alguna variable en Meteostat, documentar la estrategia para completarla con OpenWeather (y cachear).

---

Checklist (a pegar en la raíz del proyecto o en el prompt de seguimiento)
- [x] Contexto refinado (este archivo)
- [ ] Revisar y ajustar el refinamiento para tono/alcance final
- [ ] Generar `notebooks/01_data_ingest_and_eda.ipynb` con datos y EDA
- [ ] Implementar `src/data.py`, `src/windows.py`, `src/model.py`
- [ ] Crear `requirements.txt` y `README.md`
- [ ] Entrenar primer LSTM y guardar artefactos en `models/`
- [ ] Preparar `api.py` (FastAPI) básico

Si quieres, ahora puedo:
1) Generar los archivos base (`src/` y `notebooks/`) con plantillas iniciales y `requirements.txt`.
2) Implementar `notebooks/01_data_ingest_and_eda.ipynb` y ejecutar la descarga de datos (necesitaré tus API keys o las instrucciones para obtenerlas).
Indica qué opción prefieres y la continúo.