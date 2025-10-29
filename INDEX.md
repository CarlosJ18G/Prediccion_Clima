# 📚 Índice de Documentación del Proyecto

Esta es la guía completa de navegación por toda la documentación del proyecto **Predicción del Clima en Medellín usando LSTM**.

---

## 🎯 Quick Start

**¿Primera vez aquí?** Sigue esta ruta:

1. **README.md** - Visión general y guía de instalación
2. **DEPENDENCIES.md** - Entender las librerías utilizadas
3. **Notebook 01** - Ejecutar análisis exploratorio
4. **train_quick_model.py** - Entrenar primer modelo
5. **API Docs** (http://127.0.0.1:8000/docs) - Probar predicciones

---

## 📄 Archivos de Documentación

### 1. README.md
**📍 Ubicación**: `/README.md`  
**📊 Longitud**: ~500 líneas  
**🎯 Propósito**: Documentación principal del proyecto

**Contenido**:
- Descripción general del proyecto
- Características principales
- Guía de instalación paso a paso
- Uso (notebooks, scripts, API)
- Estructura del proyecto
- Modelos implementados
- Métricas y evaluación
- Referencias y recursos
- Licencia y contribuciones

**Para quién**:
- ✅ Nuevos usuarios
- ✅ Reclutadores
- ✅ Colaboradores potenciales
- ✅ Referencia general

---

### 2. DEPENDENCIES.md
**📍 Ubicación**: `/DEPENDENCIES.md`  
**📊 Longitud**: ~800 líneas  
**🎯 Propósito**: Análisis detallado de todas las dependencias

**Contenido**:
- Descripción de cada librería (22 dependencias)
- Versiones específicas y justificación
- Propósito y uso en el proyecto
- Ejemplos de código
- Alternativas consideradas
- Guías de instalación individual
- Matriz de compatibilidad
- Optimizaciones de instalación

**Para quién**:
- ✅ Desarrolladores que quieren entender el stack
- ✅ DevOps configurando entornos
- ✅ Estudiantes aprendiendo sobre herramientas
- ✅ Troubleshooting de dependencias

---

### 3. PROJECT_SUMMARY.md
**📍 Ubicación**: `/PROJECT_SUMMARY.md`  
**📊 Longitud**: ~600 líneas  
**🎯 Propósito**: Resumen ejecutivo y técnico

**Contenido**:
- Métricas del modelo entrenado
- Arquitectura del sistema (diagrama)
- Estructura detallada de archivos
- Comparación de modelos (roadmap)
- Stack tecnológico completo
- Habilidades demostradas
- Resultados y logros
- Diferenciales del proyecto
- Línea de tiempo de desarrollo
- KPIs del proyecto
- Lecciones aprendidas

**Para quién**:
- ✅ Reclutadores (visión rápida)
- ✅ Gestores de proyecto
- ✅ Presentaciones técnicas
- ✅ Portfolio showcase

---

### 4. BADGES.md
**📍 Ubicación**: `/BADGES.md`  
**📊 Longitud**: ~400 líneas  
**🎯 Propósito**: Estadísticas visuales y métricas

**Contenido**:
- Badges tecnológicos (Python, TensorFlow, etc.)
- Estadísticas de código
- Distribución de archivos
- Progreso del proyecto (checkboxes)
- Métricas de calidad
- Tamaño del proyecto
- Cobertura de funcionalidades
- Compatibilidad (Python, OS, hardware)
- Performance benchmarks
- Uso de recursos
- Achievements unlocked
- Timeline de desarrollo

**Para quién**:
- ✅ GitHub README visual
- ✅ Presentaciones con gráficos
- ✅ Tracking de progreso
- ✅ Portfolio visual

---

### 5. CHECKLIST.md
**📍 Ubicación**: `/CHECKLIST.md`  
**📊 Longitud**: ~200 líneas  
**🎯 Propósito**: Lista de tareas y progreso

**Contenido**:
- Setup inicial del proyecto
- Data pipeline tasks
- Feature engineering checklist
- Modelado y entrenamiento
- API development
- Documentación tasks
- Testing checklist
- Deployment tasks

**Para quién**:
- ✅ Gestión de proyecto
- ✅ Tracking de progreso
- ✅ Colaboradores (qué falta)
- ✅ Planning de sprints

---

### 6. RESUMEN_TECNICO.md
**📍 Ubicación**: `/RESUMEN_TECNICO.md`  
**📊 Longitud**: ~100 líneas  
**🎯 Propósito**: Resumen de 1 página

**Contenido**:
- Problema y solución (elevator pitch)
- Stack tecnológico (bullet points)
- Arquitectura recomendada
- Parámetros óptimos
- Resultados clave
- Próximos pasos

**Para quién**:
- ✅ Presentaciones ejecutivas
- ✅ Elevator pitch
- ✅ CV/Resume
- ✅ LinkedIn showcase

---

### 7. .context/context.md
**📍 Ubicación**: `/.context/context.md`  
**📊 Longitud**: ~300 líneas  
**🎯 Propósito**: Prompt original refinado para AI agent

**Contenido**:
- Contrato del proyecto
- Entregables esperados
- Decisiones técnicas
- Casos de uso
- Arquitectura de modelos
- Experimentos priorizados
- Criterios de éxito

**Para quién**:
- ✅ AI agents (Claude, GPT)
- ✅ Contexto de desarrollo
- ✅ Decisiones de diseño

---

## 📓 Jupyter Notebooks

### 01_data_ingest_and_eda.ipynb ✅
**📍 Ubicación**: `/notebooks/01_data_ingest_and_eda.ipynb`  
**📊 Celdas**: 27  
**🎯 Propósito**: Descarga y análisis exploratorio de datos

**Contenido**:
- Setup y configuración
- Descarga desde Meteostat
- Limpieza de datos
- Análisis exploratorio (EDA)
  - Estadísticas descriptivas
  - Series temporales
  - Distribuciones
  - Matriz de correlación
  - ACF/PACF
  - Boxplots por hora
- Guardado de datos procesados

**Tiempo de ejecución**: ~10-15 minutos

---

### 02_preprocessing_and_windows.ipynb ⏳
**📍 Ubicación**: `/notebooks/02_preprocessing_and_windows.ipynb`  
**📊 Celdas**: Pendiente  
**🎯 Propósito**: Feature engineering y creación de ventanas

**Contenido (Planificado)**:
- Imputación de valores faltantes
- Features temporales
- Features cíclicos (sin/cos)
- Lags y rolling stats
- Escalado con StandardScaler
- Creación de ventanas (lookback=72, horizon=24)
- División train/val/test cronológica
- Visualización de ventanas

---

### 03_modeling_lstm.ipynb ⏳
**📍 Ubicación**: `/notebooks/03_modeling_lstm.ipynb`  
**📊 Celdas**: Pendiente  
**🎯 Propósito**: Entrenamiento de modelos LSTM

**Contenido (Planificado)**:
- Baseline de persistencia
- LSTM simple
- LSTM stacked
- Callbacks (EarlyStopping, etc.)
- Training curves
- Evaluación (MAE, RMSE, R²)
- Visualizaciones de predicciones
- Análisis de residuos
- Guardado de modelos

---

### 04_experiments_gru_cnn_attention.ipynb ⏳
**📍 Ubicación**: `/notebooks/04_experiments_gru_cnn_attention.ipynb`  
**📊 Celdas**: Pendiente  
**🎯 Propósito**: Experimentos con arquitecturas avanzadas

**Contenido (Planificado)**:
- GRU vs LSTM
- Bidirectional LSTM
- CNN-LSTM (patrones locales + temporales)
- LSTM + Attention
- Comparación de métricas
- Hyperparameter tuning (Keras Tuner)
- Recomendación final
- Feature importance

---

## 💻 Código Fuente (src/)

### data.py
**📊 Líneas**: 363  
**🎯 Propósito**: Carga y limpieza de datos

**Clases/Funciones principales**:
- `WeatherDataLoader` - Clase principal
- `get_meteostat_data()` - Descarga desde Meteostat
- `get_openweather_data()` - Fallback a OpenWeather
- `clean_data()` - Limpieza y reindexado
- `save_raw_data()` - Persistencia en Parquet

---

### features.py
**📊 Líneas**: 399  
**🎯 Propósito**: Feature engineering

**Clases/Funciones principales**:
- `FeatureEngineer` - Clase principal
- `add_time_features()` - Hora, día, mes, etc.
- `add_lag_features()` - Crear lags temporales
- `add_rolling_features()` - Estadísticas móviles
- `fit_scaler()` / `transform()` - Normalización
- `save_scaler()` / `load_scaler()` - Persistencia

---

### windows.py
**📊 Líneas**: 324  
**🎯 Propósito**: Generación de ventanas para LSTM

**Clases/Funciones principales**:
- `WindowGenerator` - Clase principal
- `create_windows_numpy()` - Ventanas con NumPy
- `create_dataset_from_dataframe()` - tf.data.Dataset
- `split_train_val_test()` - División temporal

---

### model.py
**📊 Líneas**: 464  
**🎯 Propósito**: Factory de arquitecturas

**Clases/Funciones principales**:
- `ModelFactory` - Clase principal (static methods)
- `create_lstm_simple()` - LSTM básico
- `create_lstm_stacked()` - LSTM apilado
- `create_bidirectional_lstm()` - BiLSTM
- `create_gru()` - GRU
- `create_cnn_lstm()` - CNN + LSTM
- `create_lstm_attention()` - LSTM + Attention

---

### train.py
**📊 Líneas**: 268  
**🎯 Propósito**: Pipeline de entrenamiento

**Funciones principales**:
- `set_seeds()` - Reproducibilidad
- `get_callbacks()` - EarlyStopping, etc.
- `train_model()` - Loop de entrenamiento
- `save_model_and_artifacts()` - Persistencia
- CLI con argparse

---

### predict.py
**📊 Líneas**: 263  
**🎯 Propósito**: Inferencia y evaluación

**Clases/Funciones principales**:
- `WeatherPredictor` - Clase principal
- `predict()` - Predicción single-shot
- `predict_iterative()` - Multi-step iterativo
- `evaluate()` - Calcular métricas
- `calculate_metrics()` - MAE, RMSE, R², MAPE
- `baseline_persistence()` - Baseline

---

### api.py
**📊 Líneas**: 312  
**🎯 Propósito**: API REST con FastAPI

**Endpoints**:
- `GET /health` - Health check
- `POST /predict` - Predicción
- `POST /predict/iterative` - Iterativa
- `GET /model/info` - Metadata
- `POST /retrain` - Re-entrenar (opcional)

**Modelos Pydantic**:
- `PredictionRequest`
- `PredictionResponse`
- `HealthResponse`

---

## 🔧 Scripts Auxiliares

### train_quick_model.py
**📊 Líneas**: 180  
**🎯 Propósito**: Script rápido de entrenamiento

**Flujo**:
1. Cargar datos procesados
2. Feature engineering
3. Crear ventanas
4. Construir modelo LSTM simple
5. Entrenar (30 épocas, early stopping)
6. Guardar modelo y scaler

**Tiempo**: ~5-10 minutos

---

## 📊 Archivos de Datos

### data/raw/medellin_weather_raw.parquet
**Tamaño**: ~50 MB  
**Registros**: 17,255  
**Variables**: 11 (temp, humidity, precipitation, etc.)

### data/processed/medellin_weather_clean.parquet
**Tamaño**: ~80 MB  
**Registros**: 15,757 (después de dropna)  
**Variables**: 35 (4 raw + 31 engineered)

### data/processed/eda_summary.json
**Tamaño**: ~10 KB  
**Contenido**: Estadísticas, rango de fechas, metadatos

---

## 🧠 Modelos Entrenados

### models/best_model/
**Formato**: Keras SavedModel  
**Tamaño**: ~100 KB  
**Arquitectura**: LSTM Simple (27K params)

### models/scaler.pkl
**Formato**: Joblib pickle  
**Tamaño**: ~10 KB  
**Tipo**: StandardScaler con 35 features

---

## 🎯 Guías de Navegación por Rol

### 👨‍💻 Para Desarrolladores
**Ruta recomendada**:
1. README.md (setup)
2. DEPENDENCIES.md (entender stack)
3. src/data.py → src/features.py → src/windows.py
4. train_quick_model.py (ver flujo completo)
5. src/model.py (arquitecturas)
6. src/api.py (endpoints)

### 📊 Para Data Scientists
**Ruta recomendada**:
1. README.md (visión general)
2. Notebook 01 (EDA completo)
3. src/features.py (feature engineering)
4. src/model.py (arquitecturas LSTM)
5. train_quick_model.py (pipeline)
6. PROJECT_SUMMARY.md (métricas)

### 💼 Para Reclutadores
**Ruta recomendada**:
1. README.md (primer vistazo)
2. BADGES.md (métricas visuales)
3. PROJECT_SUMMARY.md (logros)
4. Notebook 01 (ver EDA)
5. API Docs http://127.0.0.1:8000/docs (demo)

### 🎓 Para Estudiantes
**Ruta recomendada**:
1. README.md (contexto)
2. DEPENDENCIES.md (aprender herramientas)
3. Notebook 01 (EDA paso a paso)
4. src/features.py (feature engineering)
5. train_quick_model.py (pipeline simplificado)
6. Experimentar con parámetros

---

## 🔍 Búsqueda Rápida

### "¿Cómo instalar?"
→ README.md - Sección "Instalación"

### "¿Qué librerías se usan?"
→ DEPENDENCIES.md - Todas las dependencias explicadas

### "¿Qué resultados obtuvieron?"
→ PROJECT_SUMMARY.md - Sección "Métricas"

### "¿Cómo funciona el LSTM?"
→ src/model.py + Notebook 03 (cuando esté listo)

### "¿Cómo usar la API?"
→ README.md - Sección "API REST" + http://127.0.0.1:8000/docs

### "¿Qué features se crean?"
→ src/features.py + Notebook 02 (cuando esté listo)

### "¿Cómo entrenar un modelo?"
→ train_quick_model.py o README.md - Sección "Uso"

### "¿Qué falta por hacer?"
→ CHECKLIST.md + BADGES.md (progreso)

---

## 📈 Mapas Mentales

### Flujo de Datos
```
Meteostat → data.py → Parquet (raw)
                  ↓
            features.py → Parquet (processed)
                  ↓
             windows.py → (X, y) arrays
                  ↓
              model.py → LSTM training
                  ↓
            SavedModel + scaler.pkl
                  ↓
               api.py → REST endpoints
```

### Flujo de Desarrollo
```
.context/context.md → Decisiones de diseño
         ↓
    README.md → Documentación inicial
         ↓
   src/*.py → Implementación modular
         ↓
  notebooks → Exploración y prototipado
         ↓
train_quick_model.py → Pipeline automatizado
         ↓
    api.py → Producción
```

---

## 📞 ¿Dónde Buscar Ayuda?

| Pregunta | Dónde buscar |
|----------|--------------|
| Instalación falla | README.md - Troubleshooting + DEPENDENCIES.md |
| Error en librería X | DEPENDENCIES.md - Buscar librería específica |
| ¿Cómo funciona feature Y? | src/features.py (docstrings) |
| ¿Qué arquitectura usar? | PROJECT_SUMMARY.md - Comparación de modelos |
| API no funciona | README.md - API REST + src/api.py |
| Modelo no converge | train_quick_model.py + src/train.py (callbacks) |
| Datos corruptos | src/data.py (cleaning) + Notebook 01 |
| ¿Qué métricas usar? | src/predict.py + PROJECT_SUMMARY.md |

---

## 🎯 Checklist de Lectura

### Lectura Básica (30 min)
- [ ] README.md completo
- [ ] DEPENDENCIES.md (overview)
- [ ] PROJECT_SUMMARY.md (métricas)

### Lectura Técnica (2 horas)
- [ ] Todos los archivos .md
- [ ] src/data.py
- [ ] src/features.py
- [ ] src/model.py
- [ ] train_quick_model.py

### Lectura Completa (1 día)
- [ ] Toda la documentación
- [ ] Todo el código src/
- [ ] Notebook 01 ejecutado
- [ ] API probada
- [ ] Modelo entrenado

---

## 📚 Recursos Externos Referenciados

### Papers
- Hochreiter & Schmidhuber (1997) - LSTM original
- Cho et al. (2014) - GRU
- Bahdanau et al. (2014) - Attention

### Libros
- Aurélien Géron - Hands-On ML (Cap 14-15)
- François Chollet - Deep Learning with Python

### Tutoriales
- TensorFlow Time Series Guide
- Keras Time Series Examples
- FastAPI Documentation

**Links completos en README.md - Sección "Referencias"**

---

## 🗂️ Estructura Visual

```
📦 Prediccion_Clima_IAA
├── 📄 README.md                    ← EMPIEZA AQUÍ
├── 📄 DEPENDENCIES.md              ← Entender stack técnico
├── 📄 PROJECT_SUMMARY.md           ← Métricas y logros
├── 📄 BADGES.md                    ← Estadísticas visuales
├── 📄 CHECKLIST.md                 ← Progreso del proyecto
├── 📄 RESUMEN_TECNICO.md           ← Resumen de 1 página
├── 📄 INDEX.md                     ← ESTE ARCHIVO
│
├── 📁 .context/
│   └── context.md                  ← Prompt original
│
├── 📁 notebooks/
│   ├── 01_data_ingest_and_eda.ipynb           ← ✅ EDA completo
│   ├── 02_preprocessing_and_windows.ipynb     ← ⏳ Pendiente
│   ├── 03_modeling_lstm.ipynb                 ← ⏳ Pendiente
│   └── 04_experiments_gru_cnn_attention.ipynb ← ⏳ Pendiente
│
├── 📁 src/
│   ├── data.py            ← Data pipeline
│   ├── features.py        ← Feature engineering
│   ├── windows.py         ← Windowing
│   ├── model.py           ← 6 arquitecturas
│   ├── train.py           ← Training pipeline
│   ├── predict.py         ← Inferencia
│   └── api.py             ← REST API
│
├── 📁 data/
│   ├── raw/               ← Datos crudos
│   └── processed/         ← Datos procesados
│
├── 📁 models/
│   ├── best_model/        ← Modelo entrenado
│   └── scaler.pkl         ← Escalador
│
├── 🛠️ train_quick_model.py  ← Script rápido
├── 📋 requirements.txt      ← Dependencias
└── 📋 .gitignore           ← Git ignore
```

---

<div align="center">

## 🎯 Navegación Rápida

| Quiero... | Ir a... |
|-----------|---------|
| **Empezar** | [README.md](README.md) |
| **Instalar** | [README.md#instalación](README.md#🔧-instalación) |
| **Entender el stack** | [DEPENDENCIES.md](DEPENDENCIES.md) |
| **Ver métricas** | [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) |
| **Ver progreso** | [BADGES.md](BADGES.md) |
| **Explorar datos** | [notebooks/01_data_ingest_and_eda.ipynb](notebooks/01_data_ingest_and_eda.ipynb) |
| **Entrenar modelo** | [train_quick_model.py](train_quick_model.py) |
| **Usar API** | http://127.0.0.1:8000/docs |

</div>

---

**Última Actualización**: 28 de octubre de 2025  
**Versión del Índice**: 1.0.0  
**Total de Documentos**: 13 archivos
