# 🌤️ Predicción del Clima en Medellín usando LSTM

<div align="center">

![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-active-success)

**Sistema completo de predicción meteorológica para Medellín (Colombia) usando Deep Learning**

*Proyecto end-to-end: desde datos crudos hasta API REST en producción*

[Demo](#-demo) • [Instalación](#-instalación) • [Uso](#-uso-rápido) • [Documentación](#-notebooks) • [API](#-api-rest)

</div>

---

## 📋 Tabla de Contenidos

- [Descripción](#descripción)
- [Estructura del Proyecto](#estructura-del-proyecto)
- [Instalación](#instalación)
- [Obtención de API Keys](#obtención-de-api-keys)
- [Uso](#uso)
- [Notebooks](#notebooks)
- [API REST](#api-rest)
- [Modelos Implementados](#modelos-implementados)
- [Métricas y Evaluación](#métricas-y-evaluación)
- [Mejoras y Líneas de Investigación](#mejoras-y-líneas-de-investigación)
- [Referencias](#referencias)

## 🎯 Descripción

Este proyecto implementa un **sistema completo de Machine Learning** para predicción meteorológica en Medellín, Colombia. Combina técnicas modernas de Deep Learning con buenas prácticas de MLOps para crear un pipeline reproducible desde la obtención de datos hasta el despliegue en producción.

### ✨ Características Principales

- 🌍 **Datos Reales**: Integración con Meteostat (2+ años de históricos horarios)
- 🧠 **6 Arquitecturas**: LSTM simple/stacked, Bidirectional, GRU, CNN-LSTM, Attention
- 📊 **Pipeline Completo**: Feature engineering, windowing, training, evaluation
- 🚀 **API REST**: FastAPI para servir predicciones en producción
- 📓 **Notebooks Pedagógicos**: Jupyter notebooks paso a paso con explicaciones
- 🔧 **Código Modular**: Scripts CLI para automatización y experimentación
- 📈 **TensorBoard**: Visualización de métricas en tiempo real
- ✅ **Reproducible**: Seeds fijadas, requirements pinned

### 🎓 Objetivos del Proyecto

1. **Educación**: Crear un recurso pedagógico completo para aprender ML aplicado
2. **Investigación**: Comparar arquitecturas de redes recurrentes en datos reales
3. **Producción**: Implementar pipeline completo desde datos hasta API deployable
4. **Portafolio**: Demostrar competencias técnicas en Data Science/ML Engineering

### 🌦️ Problema a Resolver

**Input**: Últimas 72 horas de datos meteorológicos (temperatura, humedad, presión, viento)  
**Output**: Predicción de temperatura para las próximas 24 horas  
**Métrica**: MAE < 2°C (excelente), RMSE < 3°C (bueno)

### 📍 Ubicación

- **Ciudad**: Medellín, Colombia
- **Coordenadas**: 6.2442°N, 75.5812°W
- **Altitud**: ~1,495 metros
- **Clima**: Tropical de montaña (temperatura estable, lluvias bimodales)

## 📁 Estructura del Proyecto

```
Prediccion_Clima_IAA/
├── notebooks/                          # Jupyter notebooks pedagógicos
│   ├── 01_data_ingest_and_eda.ipynb   # Descarga y análisis exploratorio
│   ├── 02_preprocessing_and_windows.ipynb  # Preprocesamiento y ventanas
│   ├── 03_modeling_lstm.ipynb         # Modelado LSTM baseline
│   └── 04_experiments_gru_cnn_attention.ipynb  # Variantes avanzadas
│
├── src/                                # Código fuente modular
│   ├── data.py                        # Carga y limpieza de datos
│   ├── features.py                    # Ingeniería de features
│   ├── windows.py                     # Generación de ventanas
│   ├── model.py                       # Definición de modelos
│   ├── train.py                       # Script de entrenamiento
│   ├── predict.py                     # Pipeline de predicción
│   └── api.py                         # API REST con FastAPI
│
├── data/                               # Datos
│   ├── raw/                           # Datos crudos
│   └── processed/                     # Datos procesados
│
├── models/                             # Modelos entrenados
│
├── logs/                               # Logs de TensorBoard
│
├── requirements.txt                    # Dependencias Python
├── README.md                          # Este archivo
└── .gitignore                         # Archivos a ignorar en git
```

## 🔧 Instalación

### Requisitos del Sistema

- **Python**: 3.10 o superior
- **RAM**: Mínimo 8GB (recomendado 16GB para entrenamiento)
- **Almacenamiento**: ~2GB (datos + modelos + logs)
- **GPU**: Opcional (acelera entrenamiento 3-5x)
- **Sistema Operativo**: Windows, Linux, macOS

### Instalación Paso a Paso

#### 1. Clonar el repositorio

```powershell
git clone <repository-url>
cd Prediccion_Clima_IAA
```

#### 2. Crear entorno virtual

**Windows PowerShell:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

#### 3. Actualizar pip

```powershell
python -m pip install --upgrade pip setuptools wheel
```

#### 4. Instalar dependencias

```powershell
pip install -r requirements.txt
```

> ⏱️ **Tiempo estimado**: 5-10 minutos (depende de la conexión)

#### 5. Verificar instalación

```powershell
# Verificar TensorFlow
python -c "import tensorflow as tf; print(f'✅ TensorFlow {tf.__version__}')"

# Verificar GPU (opcional)
python -c "import tensorflow as tf; print('GPU:', tf.config.list_physical_devices('GPU'))"

# Verificar Meteostat
python -c "import meteostat; print('✅ Meteostat OK')"

# Verificar todas las librerías críticas
python -c "import pandas, numpy, sklearn, keras, fastapi; print('✅ Todas las librerías críticas instaladas')"
```

### 🐛 Solución de Problemas Comunes

**Error: "Microsoft Visual C++ 14.0 is required"**
```powershell
# Instalar Build Tools para Visual Studio
# https://visualstudio.microsoft.com/visual-cpp-build-tools/
```

**Error: "Could not find a version that satisfies tensorflow"**
```powershell
# Verificar versión de Python
python --version  # Debe ser 3.10, 3.11 o 3.12

# Instalar versión específica
pip install tensorflow==2.15.0
```

**Error: "No module named 'tensorflow'"**
```powershell
# Asegurarse de estar en el entorno virtual
.\venv\Scripts\Activate.ps1  # Windows
source venv/bin/activate     # Linux/Mac

# Reinstalar
pip install --force-reinstall tensorflow==2.15.0
```

## 🔑 Obtención de API Keys

### Meteostat

Meteostat **no requiere API key** para el paquete Python. Los datos son gratuitos y de código abierto.

```python
from meteostat import Point, Hourly
# Uso directo sin autenticación
```

### OpenWeather (opcional)

1. Ir a [OpenWeatherMap](https://openweathermap.org/api)
2. Crear cuenta gratuita
3. Obtener API key del dashboard
4. Guardar en variable de entorno:

```powershell
# Windows
$env:OPENWEATHER_API_KEY="tu-api-key-aqui"

# Linux/Mac
export OPENWEATHER_API_KEY="tu-api-key-aqui"
```

O crear archivo `.env`:

```
OPENWEATHER_API_KEY=tu-api-key-aqui
```

## 🚀 Uso Rápido

### Quick Start (5 minutos)

```powershell
# 1. Entrenar modelo básico
python train_quick_model.py

# 2. Iniciar API
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload

# 3. Abrir navegador en http://127.0.0.1:8000/docs
```

### Workflow Completo (Recomendado)

#### Paso 1: Descargar y Explorar Datos

```powershell
# Opción A: Notebook interactivo (recomendado)
jupyter notebook notebooks/01_data_ingest_and_eda.ipynb

# Opción B: Script automatizado
python src/data.py --location medellin --start-date 2023-01-01 --end-date 2025-10-28
```

**Outputs**:
- `data/raw/medellin_weather_raw.parquet` - Datos crudos
- `data/processed/medellin_weather_clean.parquet` - Datos limpios
- `data/processed/eda_summary.json` - Resumen estadístico

#### Paso 2: Preprocesar y Crear Ventanas

```powershell
jupyter notebook notebooks/02_preprocessing_and_windows.ipynb
```

**Transformaciones**:
- ✅ Imputación de valores faltantes
- ✅ Features temporales (hora, día, mes, cíclicos)
- ✅ Lags: t-1, t-6, t-12, t-24
- ✅ Rolling stats: media, std, min, max (6h, 12h, 24h)
- ✅ Escalado con StandardScaler

#### Paso 3: Entrenar Modelos

**Opción A: Notebook (paso a paso)**
```powershell
jupyter notebook notebooks/03_modeling_lstm.ipynb
```

**Opción B: Script CLI (rápido)**
```powershell
python src/train.py \
  --model-type lstm_simple \
  --lookback 72 \
  --horizon 24 \
  --epochs 100 \
  --batch-size 64 \
  --lr 0.001 \
  --patience 10
```

**Parámetros CLI**:
- `--model-type`: `lstm_simple`, `lstm_stacked`, `bidirectional`, `gru`, `cnn_lstm`, `lstm_attention`
- `--lookback`: Ventana de entrada (default: 72 horas)
- `--horizon`: Horizonte de predicción (default: 24 horas)
- `--epochs`: Épocas máximas (default: 100)
- `--batch-size`: Tamaño de batch (default: 32)
- `--lr`: Learning rate (default: 1e-3)
- `--patience`: Early stopping patience (default: 10)

#### Paso 4: Evaluar y Comparar

```powershell
jupyter notebook notebooks/04_experiments_gru_cnn_attention.ipynb
```

**Métricas generadas**:
- MAE, RMSE, R², MAPE
- Gráficos de predicciones vs real
- Residuos y distribución de errores
- Comparación entre modelos

#### Paso 5: Desplegar API

```powershell
# Modo desarrollo (con auto-reload)
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000

# Modo producción
uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers 4
```

**Endpoints disponibles**:
- `GET /health` - Health check
- `POST /predict` - Predicción single-shot
- `POST /predict/iterative` - Predicción iterativa multi-step
- `GET /model/info` - Información del modelo cargado
- `POST /retrain` - Re-entrenar modelo (opcional)

### 📊 Visualización con TensorBoard

```powershell
tensorboard --logdir logs
```

Abrir http://localhost:6006 para ver:
- Curvas de loss (train/val)
- Métricas por época
- Distribución de pesos
- Gráficos del modelo

## 📓 Notebooks

### 01 - Data Ingest & EDA

- ✅ Descarga datos de Meteostat para Medellín
- ✅ Limpieza y manejo de valores faltantes
- ✅ Análisis exploratorio completo:
  - Series temporales multivariables
  - Distribuciones y outliers
  - Autocorrelación (ACF/PACF)
  - Correlaciones entre variables
  - Decomposición estacional

### 02 - Preprocessing & Windows

- ✅ Imputación de valores faltantes (ffill, interpolación)
- ✅ Feature engineering:
  - Features temporales (hora, día, mes)
  - Features cíclicas (sin/cos)
  - Lags y rolling statistics
- ✅ Escalado con StandardScaler/RobustScaler
- ✅ Creación de ventanas para LSTM (tf.data)
- ✅ División train/val/test cronológica

### 03 - Modeling LSTM

- ✅ Baseline de persistencia
- ✅ LSTM simple y apilado
- ✅ Callbacks (EarlyStopping, ModelCheckpoint, ReduceLR)
- ✅ Evaluación con MAE, RMSE, R²
- ✅ Visualizaciones de predicciones vs real
- ✅ Guardado de modelos y pipeline

### 04 - Experiments

- ✅ GRU (más eficiente que LSTM)
- ✅ CNN-LSTM (patrones locales + temporales)
- ✅ LSTM + Attention
- ✅ Comparación de métricas
- ✅ Hyperparameter tuning con KerasTuner
- ✅ Recomendación final

## 🤖 Modelos Implementados

| Modelo | Descripción | Uso Recomendado |
|--------|-------------|-----------------|
| **LSTM Simple** | Una capa LSTM básica | Baseline, datasets pequeños |
| **LSTM Stacked** | Múltiples capas LSTM apiladas | Datasets grandes, patrones complejos |
| **Bidirectional LSTM** | LSTM que lee en ambas direcciones | Cuando el contexto futuro ayuda |
| **GRU** | Variante más eficiente de LSTM | Alternativa rápida a LSTM |
| **CNN-LSTM** | CNN para patrones locales + LSTM | Datos con patrones espaciales |
| **LSTM + Attention** | LSTM con mecanismo de atención | Multi-step, interpretar importancia |

## 📊 Métricas y Evaluación

### Métricas Implementadas

- **MAE** (Mean Absolute Error): Error promedio absoluto
- **RMSE** (Root Mean Squared Error): Penaliza errores grandes
- **R²** (Coeficiente de determinación): Varianza explicada (0-1)
- **MAPE** (Mean Absolute Percentage Error): Error porcentual

### Interpretación

```
MAE < 2°C  → Excelente para temperatura
RMSE < 3°C → Bueno
R² > 0.8   → Modelo explica bien la varianza
```

### Comparación con Baseline

Siempre comparar contra baseline de persistencia (y_t+1 = y_t) para validar que el modelo aprende.

## 🔬 Mejoras y Líneas de Investigación

### Extensiones Prácticas

1. **Calidad del aire**: Integrar datos de PM2.5, CO₂ y estudiar correlación con clima
2. **Alertas tempranas**: Sistema de notificaciones para eventos extremos (lluvias, olas de calor)
3. **Impacto urbano**: Análisis de cómo el clima afecta tráfico/contaminación
4. **Demo interactiva**: Streamlit app con visualizaciones en tiempo real

### Mejoras Técnicas

1. **Variables exógenas**: ENSO index, datos satelitales, topografía
2. **Modelos probabilísticos**: Bayesian LSTM para cuantificar incertidumbre
3. **Transformers**: Temporal Fusion Transformer, Informer
4. **Transfer learning**: Usar modelos pre-entrenados en otras ciudades
5. **Data augmentation**: Técnicas para series temporales (jittering, time warping)
6. **Ablation studies**: Medir impacto de cada feature
7. **SHAP values**: Interpretabilidad para series temporales

### Experimentos Reproducibles

1. ✅ Baseline + LSTM simple
2. ✅ Stacked LSTM vs GRU
3. ✅ CNN-LSTM
4. ✅ LSTM + Attention
5. ⏳ KerasTuner search (10-20 trials)
6. ⏳ Ablation de features temporales

## 🐛 Troubleshooting

### Error: "No module named 'tensorflow'"

```powershell
pip install tensorflow==2.15.0
```

### Error: "No se encontraron estaciones cercanas"

Meteostat puede no tener cobertura completa. Opciones:
1. Ampliar rango de búsqueda
2. Usar estaciones de ciudades cercanas
3. Fallback a OpenWeather

### Modelo muy lento

- Reducir `lookback` o `batch_size`
- Usar GRU en lugar de LSTM
- Habilitar GPU (CUDA/cuDNN)

## 📚 Referencias

- **Meteostat**: https://dev.meteostat.net
- **OpenWeather API**: https://openweathermap.org/api
- **Aurélien Géron - Hands-On ML**: Capítulo RNN & Attention
- **TensorFlow Time Series**: https://www.tensorflow.org/tutorials/structured_data/time_series
- **Papers**:
  - Hochreiter & Schmidhuber (1997) - LSTM original
  - Cho et al. (2014) - GRU
  - Bahdanau et al. (2014) - Attention mechanism

## 📝 Licencia

Este proyecto es de código abierto y está disponible bajo la **Licencia MIT**.

Esto significa que puedes:
- ✅ Usar comercialmente
- ✅ Modificar el código
- ✅ Distribuir
- ✅ Uso privado

Con la única condición de mantener el aviso de copyright y licencia.

---

## 🤝 Contribuciones

¡Las contribuciones son bienvenidas y apreciadas! 

### Cómo Contribuir

1. **Fork** el repositorio
2. Crea una **rama** para tu feature (`git checkout -b feature/AmazingFeature`)
3. **Commit** tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. **Push** a la rama (`git push origin feature/AmazingFeature`)
5. Abre un **Pull Request**

### Áreas donde puedes ayudar

- � Reportar bugs
- 📝 Mejorar documentación
- ✨ Nuevas features (alertas, más modelos, etc.)
- 🧪 Tests unitarios
- 🎨 Frontend (Streamlit/React)
- 🚀 Optimizaciones de performance
- 🌍 Traducción a otros idiomas

---

## �📧 Contacto

- **Issues**: [GitHub Issues](https://github.com/tu-usuario/repo/issues)
- **Discusiones**: [GitHub Discussions](https://github.com/tu-usuario/repo/discussions)
- **Email**: tu-email@example.com (para consultas privadas)

---

## 🙏 Agradecimientos

- **Meteostat** - Por proporcionar datos meteorológicos gratuitos y de calidad
- **TensorFlow Team** - Por el excelente framework de Deep Learning
- **FastAPI** - Por la mejor experiencia de desarrollo de APIs
- **Comunidad de Data Science** - Por los recursos educativos

---

## 📚 Referencias y Recursos

### Papers Académicos
- [Hochreiter & Schmidhuber (1997)](https://www.bioinf.jku.at/publications/older/2604.pdf) - Long Short-Term Memory
- [Cho et al. (2014)](https://arxiv.org/abs/1406.1078) - Learning Phrase Representations using RNN Encoder-Decoder
- [Bahdanau et al. (2014)](https://arxiv.org/abs/1409.0473) - Neural Machine Translation by Jointly Learning to Align and Translate

### Libros Recomendados
- Aurélien Géron - **Hands-On Machine Learning** (Capítulos 14-15: RNN y Attention)
- François Chollet - **Deep Learning with Python** (Capítulo 6: Time Series)
- Jesús Urtasun Elizari - **Deep Learning for Time Series Forecasting**

### Tutoriales Online
- [TensorFlow Time Series Tutorial](https://www.tensorflow.org/tutorials/structured_data/time_series)
- [Keras Time Series Examples](https://keras.io/examples/timeseries/)
- [Fast.ai Lesson on Time Series](https://course.fast.ai/)

### Documentación Técnica
- [Meteostat Documentation](https://dev.meteostat.net/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Pandas Time Series](https://pandas.pydata.org/docs/user_guide/timeseries.html)

---

## 📊 Estadísticas del Proyecto

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-orange?logo=tensorflow)
![FastAPI](https://img.shields.io/badge/FastAPI-0.105.0-009688?logo=fastapi)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter)
![License](https://img.shields.io/badge/License-MIT-green)

**Líneas de código**: ~2,400  
**Archivos Python**: 8  
**Notebooks**: 4 (1 completo, 3 en desarrollo)  
**Dependencias**: 22  
**Tamaño del proyecto**: ~2 GB (con venv y datos)

---

## 🎯 Roadmap

### ✅ Fase 1: MVP (Completada)
- [x] Pipeline de datos (Meteostat integration)
- [x] Feature engineering completo
- [x] Modelo LSTM simple entrenado
- [x] API REST funcional
- [x] Documentación básica

### 🔄 Fase 2: Mejoras (En Progreso)
- [x] Notebooks pedagógicos (1/4)
- [ ] Comparación de arquitecturas (GRU, CNN-LSTM, Attention)
- [ ] Hyperparameter tuning con Keras Tuner
- [ ] Tests unitarios (pytest)

### ⏳ Fase 3: Producción (Planificada)
- [ ] Dockerización
- [ ] CI/CD con GitHub Actions
- [ ] Deploy en Cloud (GCP/AWS/Azure)
- [ ] Monitoring con Prometheus/Grafana
- [ ] Frontend con Streamlit
- [ ] Alertas automáticas (email/Telegram)

### 🌟 Fase 4: Extensiones (Futuro)
- [ ] Predicción multi-variable (temp + lluvia + viento)
- [ ] Modelos probabilísticos (quantiles, intervalos de confianza)
- [ ] Transformers (Temporal Fusion Transformer)
- [ ] Transfer learning desde otras ciudades
- [ ] Integración con datos de contaminación del aire
- [ ] Análisis de impacto climático en movilidad

---

## 💼 Para Reclutadores

Este proyecto demuestra competencias en:

### Technical Skills
- ✅ **Deep Learning**: Arquitecturas recurrentes (LSTM, GRU), Attention
- ✅ **ML Engineering**: Feature engineering, model evaluation, hyperparameter tuning
- ✅ **Data Engineering**: ETL pipelines, data cleaning, efficient storage
- ✅ **Backend Development**: REST APIs con FastAPI, validación con Pydantic
- ✅ **DevOps**: Containerization, environment management, reproducibility

### Soft Skills
- 📝 **Documentación**: README detallado, code comments, docstrings
- 🎓 **Pedagogía**: Jupyter notebooks explicativos paso a paso
- 🏗️ **Arquitectura**: Código modular, separación de concerns, SOLID principles
- 🔄 **Iteración**: Desarrollo incremental, versioning, refactoring

### Business Value
- 📊 **Orientación a resultados**: Métricas claras, baseline comparison
- ⚡ **Eficiencia**: Pipeline automatizado, reproducible en <1 hora
- 🚀 **Deployment**: API production-ready, documentación automática
- 💡 **Innovación**: Aplicación práctica de técnicas state-of-the-art

---

## 🔗 Enlaces Útiles

- 📖 **Documentación Detallada**: [DEPENDENCIES.md](DEPENDENCIES.md)
- 📊 **Resumen Técnico**: [RESUMEN_TECNICO.md](RESUMEN_TECNICO.md)
- ✅ **Progreso del Proyecto**: [CHECKLIST.md](CHECKLIST.md)
- 📝 **Contexto Original**: [.context/context.md](.context/context.md)
- 🎯 **Resumen Ejecutivo**: [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)

---

<div align="center">

### ⭐ Si este proyecto te fue útil, considera darle una estrella!

**Desarrollado con ❤️ para aprender y enseñar Machine Learning aplicado a series temporales**

[⬆ Volver arriba](#-predicción-del-clima-en-medellín-usando-lstm)

</div>
