# 📦 Dependencias del Proyecto

Este documento describe en detalle todas las librerías utilizadas en el proyecto, su propósito, versión y justificación.

---

## 📋 Tabla de Contenidos

- [Core Dependencies](#core-dependencies)
- [Deep Learning](#deep-learning)
- [Data Science](#data-science)
- [Visualization](#visualization)
- [API & Production](#api--production)
- [Development Tools](#development-tools)
- [Versiones Completas](#versiones-completas)

---

## 🔥 Core Dependencies

### Python 3.10+
**Versión**: 3.10 o superior  
**Propósito**: Lenguaje base del proyecto  
**Por qué**: Compatibilidad con TensorFlow 2.15, type hints mejorados, pattern matching

---

## 🧠 Deep Learning

### TensorFlow 2.15.0
**Versión**: 2.15.0  
**Propósito**: Framework de Deep Learning  
**Uso en el proyecto**:
- Construcción de modelos LSTM, GRU, CNN-LSTM
- Capa Attention personalizada
- Optimizadores (Adam, RMSprop)
- Callbacks (EarlyStopping, ModelCheckpoint, ReduceLR)
- TensorBoard logging

**Por qué esta versión**: 
- Última versión estable con Keras integrado
- Mejor soporte para Python 3.10-3.12
- Optimizaciones de CPU (oneDNN)
- Compatible con CUDA 11.8+ para GPU

**Alternativas consideradas**: PyTorch (más verboso para series temporales)

**Instalación**:
```bash
pip install tensorflow==2.15.0
```

**Verificación**:
```python
import tensorflow as tf
print(tf.__version__)  # 2.15.0
print(tf.config.list_physical_devices('GPU'))  # Verifica GPU
```

---

### Keras 3.0+ (incluido en TensorFlow)
**Versión**: Integrado en TF 2.15  
**Propósito**: API de alto nivel para redes neuronales  
**Uso en el proyecto**:
- `keras.layers`: LSTM, GRU, Dense, Dropout, Conv1D, Attention
- `keras.models.Model`: API Funcional para arquitecturas complejas
- `keras.callbacks`: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
- `keras.optimizers.Adam`: Optimizador principal

**Por qué Keras**:
- API intuitiva y pythónica
- Documentación excelente
- Comunidad activa
- Permite rápida prototipación

---

### Keras Tuner 1.4.6
**Versión**: 1.4.6  
**Propósito**: Búsqueda de hiperparámetros  
**Uso en el proyecto**:
- Optimización de arquitecturas LSTM
- Grid search, random search, Bayesian optimization
- Tuning de learning rate, units, dropout, lookback

**Estrategias implementadas**:
- `RandomSearch`: Exploración rápida
- `BayesianOptimization`: Búsqueda inteligente
- `Hyperband`: Eficiente con early stopping

**Ejemplo de uso**:
```python
from keras_tuner import RandomSearch

tuner = RandomSearch(
    build_model,
    objective='val_loss',
    max_trials=20,
    directory='tuning',
    project_name='lstm_weather'
)
```

**Instalación**:
```bash
pip install keras-tuner==1.4.6
```

---

## 📊 Data Science

### Pandas 2.1.3
**Versión**: 2.1.3  
**Propósito**: Manipulación de datos estructurados  
**Uso en el proyecto**:
- Carga de datos desde Meteostat
- Operaciones de time series (reindex, resample)
- Feature engineering (lag, rolling)
- Guardado en Parquet (eficiente)
- Manejo de timestamps con timezone

**Funcionalidades clave usadas**:
- `pd.date_range()` - Generar índices temporales
- `df.rolling()` - Estadísticas móviles
- `df.shift()` - Crear lags
- `df.to_parquet()` - Serialización eficiente
- `df.reindex()` - Rellenar gaps temporales

**Por qué 2.1.3**:
- Soporte para PyArrow 14.0
- Mejoras en manejo de timezones
- copy-on-write mejorado

**Instalación**:
```bash
pip install pandas==2.1.3
```

---

### NumPy 1.24.3
**Versión**: 1.24.3  
**Propósito**: Computación numérica  
**Uso en el proyecto**:
- Arrays para features y targets
- Operaciones vectorizadas (sin/cos para features cíclicos)
- Creación de ventanas de entrada
- Normalización y escalado

**Operaciones críticas**:
- `np.sin()`, `np.cos()` - Features cíclicos
- `np.array()` - Conversión de listas
- `np.random.seed()` - Reproducibilidad
- `np.concatenate()` - Concatenar ventanas

**Por qué 1.24.3**:
- Compatible con TensorFlow 2.15
- NumPy 2.0 aún tiene issues con algunas libs

**Instalación**:
```bash
pip install numpy==1.24.3
```

---

### Scikit-learn 1.3.2
**Versión**: 1.3.2  
**Propósito**: Machine Learning clásico y preprocessing  
**Uso en el proyecto**:
- `StandardScaler` - Normalización Z-score
- `RobustScaler` - Escalado robusto a outliers
- Métricas: `mean_absolute_error`, `mean_squared_error`, `r2_score`
- `train_test_split` - División de datos (aunque usamos temporal)

**Escaladores implementados**:
```python
from sklearn.preprocessing import StandardScaler, RobustScaler

# StandardScaler: (x - mean) / std
scaler = StandardScaler()

# RobustScaler: usa mediana y IQR (mejor para outliers)
scaler = RobustScaler()
```

**Métricas usadas**:
```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)
```

**Instalación**:
```bash
pip install scikit-learn==1.3.2
```

---

### SciPy 1.11.4
**Versión**: 1.11.4  
**Propósito**: Computación científica  
**Uso en el proyecto**:
- Estadísticas avanzadas
- Interpolación de valores faltantes
- Tests de estacionariedad

**Funciones usadas**:
- `scipy.stats` - Distribuciones estadísticas
- `scipy.interpolate` - Imputación de NaN

**Instalación**:
```bash
pip install scipy==1.11.4
```

---

### Statsmodels 0.14.0
**Versión**: 0.14.0  
**Propósito**: Análisis estadístico de series temporales  
**Uso en el proyecto**:
- ACF (Autocorrelation Function)
- PACF (Partial Autocorrelation Function)
- Seasonal decomposition (trend, seasonal, residual)
- Tests de estacionariedad (ADF, KPSS)

**Visualizaciones generadas**:
```python
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

# ACF/PACF para decidir lookback óptimo
plot_acf(series, lags=72)
plot_pacf(series, lags=72)

# Descomposición estacional
decomposition = seasonal_decompose(series, model='additive', period=24)
```

**Instalación**:
```bash
pip install statsmodels==0.14.0
```

---

## 📊 Visualization

### Matplotlib 3.8.2
**Versión**: 3.8.2  
**Propósito**: Visualización estática  
**Uso en el proyecto**:
- Series temporales de múltiples variables
- Histogramas y distribuciones
- Scatter plots de predicciones vs real
- Gráficos de residuos

**Estilos usados**:
```python
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 11
```

**Tipos de gráficos**:
- Line plots - Series temporales
- Histogramas - Distribuciones
- Box plots - Variabilidad por hora
- Scatter plots - Predicciones vs real

**Instalación**:
```bash
pip install matplotlib==3.8.2
```

---

### Seaborn 0.13.0
**Versión**: 0.13.0  
**Propósito**: Visualización estadística  
**Uso en el proyecto**:
- Heatmaps de correlación
- Distribuciones con KDE
- Pairplots de variables
- Boxplots estilizados

**Gráficos destacados**:
```python
import seaborn as sns

# Heatmap de correlación
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')

# Distribuciones con KDE
sns.histplot(data, kde=True)

# Paletas de colores
sns.set_palette("husl")
```

**Instalación**:
```bash
pip install seaborn==0.13.0
```

---

### Plotly 5.18.0
**Versión**: 5.18.0  
**Propósito**: Visualización interactiva  
**Uso en el proyecto**:
- Time series interactivas con zoom
- Hover tooltips con información detallada
- Comparación de múltiples modelos
- Gráficos 3D de hiperparámetros

**Ventajas de Plotly**:
- Interactividad (zoom, pan, hover)
- Exportable a HTML
- Profesional para presentaciones

**Ejemplo de uso**:
```python
import plotly.graph_objects as go

fig = go.Figure()
fig.add_trace(go.Scatter(x=dates, y=real, name='Real'))
fig.add_trace(go.Scatter(x=dates, y=pred, name='Predicción'))
fig.show()
```

**Instalación**:
```bash
pip install plotly==5.18.0
```

---

## 🌐 API & Production

### FastAPI 0.105.0
**Versión**: 0.105.0  
**Propósito**: Framework web moderno para APIs  
**Uso en el proyecto**:
- Endpoints REST para predicciones
- Documentación automática (Swagger/ReDoc)
- Validación con Pydantic
- CORS middleware

**Endpoints implementados**:
- `GET /health` - Health check
- `POST /predict` - Predicción
- `POST /predict/iterative` - Predicción multi-step
- `GET /model/info` - Metadata del modelo
- `POST /retrain` - Re-entrenamiento (opcional)

**Por qué FastAPI**:
- ⚡ Más rápido que Flask (basado en Starlette)
- 📝 Documentación automática (Swagger UI)
- ✅ Validación con type hints
- 🔄 Async/await nativo
- 🎯 Productionready

**Ejemplo de endpoint**:
```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class PredictionRequest(BaseModel):
    sequence: List[List[float]]
    horizon: int = 24

@app.post("/predict")
def predict(request: PredictionRequest):
    return {"predictions": model.predict(request.sequence)}
```

**Instalación**:
```bash
pip install fastapi==0.105.0
```

---

### Uvicorn 0.25.0
**Versión**: 0.25.0  
**Propósito**: Servidor ASGI para FastAPI  
**Uso en el proyecto**:
- Servir la API en desarrollo y producción
- Auto-reload en modo desarrollo
- Múltiples workers en producción

**Comandos usados**:
```bash
# Desarrollo (con auto-reload)
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000

# Producción (múltiples workers)
uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers 4
```

**Instalación**:
```bash
pip install uvicorn==0.25.0
```

---

### Pydantic 2.5.0
**Versión**: 2.5.0  
**Propósito**: Validación de datos  
**Uso en el proyecto**:
- Validación de requests/responses de API
- Type checking en runtime
- Serialización JSON

**Modelos definidos**:
```python
from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    sequence: List[List[float]] = Field(..., description="Input sequence")
    horizon: int = Field(24, ge=1, le=168)
    inverse_scale: bool = True
```

**Instalación**:
```bash
pip install pydantic==2.5.0
```

---

## 🗄️ Data Sources

### Meteostat 1.6.5
**Versión**: 1.6.5  
**Propósito**: Acceso a datos meteorológicos históricos  
**Uso en el proyecto**:
- Descarga de datos horarios para Medellín
- Búsqueda de estaciones cercanas
- Datos gratuitos sin API key

**Variables obtenidas**:
- `temp` - Temperatura (°C)
- `rhum` - Humedad relativa (%)
- `prcp` - Precipitación (mm)
- `wspd` - Velocidad del viento (km/h)
- `pres` - Presión atmosférica (hPa)
- `dwpt` - Punto de rocío (°C)
- `wdir` - Dirección del viento (°)

**Ejemplo de uso**:
```python
from meteostat import Point, Hourly
from datetime import datetime, timedelta

# Coordenadas de Medellín
location = Point(6.2442, -75.5812)

# Descargar últimos 2 años
start = datetime.now() - timedelta(days=730)
end = datetime.now()

data = Hourly(location, start, end)
df = data.fetch()
```

**Ventajas**:
- Gratuito (no requiere API key)
- Cobertura global
- Datos confiables (NOAA, DWD)
- Fácil de usar

**Instalación**:
```bash
pip install meteostat==1.6.5
```

---

### PyArrow 14.0.1
**Versión**: 14.0.1  
**Propósito**: Leer/escribir archivos Parquet  
**Uso en el proyecto**:
- Guardado eficiente de DataFrames
- Compresión automática
- Mejor performance que CSV

**Por qué Parquet**:
- 10x más pequeño que CSV
- Preserva tipos de datos
- Lectura más rápida
- Soporta compresión (snappy, gzip)

**Ejemplo de uso**:
```python
# Guardar
df.to_parquet('data/processed/weather.parquet')

# Cargar
df = pd.read_parquet('data/processed/weather.parquet')
```

**Instalación**:
```bash
pip install pyarrow==14.0.1
```

---

## 🛠️ Development Tools

### Jupyter 1.0.0
**Versión**: 1.0.0  
**Propósito**: Notebooks interactivos  
**Uso en el proyecto**:
- 4 notebooks pedagógicos paso a paso
- Exploración de datos
- Prototipación rápida
- Documentación ejecutable

**Notebooks creados**:
1. `01_data_ingest_and_eda.ipynb` - EDA completo
2. `02_preprocessing_and_windows.ipynb` - Feature engineering
3. `03_modeling_lstm.ipynb` - Entrenamiento de modelos
4. `04_experiments_gru_cnn_attention.ipynb` - Experimentos avanzados

**Instalación**:
```bash
pip install jupyter==1.0.0
```

---

### Joblib 1.3.2
**Versión**: 1.3.2  
**Propósito**: Serialización de objetos Python  
**Uso en el proyecto**:
- Guardar/cargar scalers (StandardScaler, RobustScaler)
- Persistencia de pipelines de preprocessing
- Compresión eficiente

**Ejemplo de uso**:
```python
import joblib

# Guardar scaler
joblib.dump(scaler, 'models/scaler.pkl')

# Cargar scaler
scaler = joblib.load('models/scaler.pkl')
```

**Instalación**:
```bash
pip install joblib==1.3.2
```

---

### Python-dotenv 1.0.0
**Versión**: 1.0.0  
**Propósito**: Manejo de variables de entorno  
**Uso en el proyecto**:
- API keys (OpenWeather)
- Configuración de entorno
- Separación de secrets del código

**Ejemplo de uso**:
```python
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv('OPENWEATHER_API_KEY')
```

**Archivo `.env`**:
```
OPENWEATHER_API_KEY=tu-api-key-aqui
MODEL_PATH=models/best_model
SCALER_PATH=models/scaler.pkl
```

**Instalación**:
```bash
pip install python-dotenv==1.0.0
```

---

## 📝 Versiones Completas

### requirements.txt
```txt
# Deep Learning
tensorflow==2.15.0
keras-tuner==1.4.6

# Data Science
pandas==2.1.3
numpy==1.24.3
scikit-learn==1.3.2
scipy==1.11.4
statsmodels==0.14.0

# Visualization
matplotlib==3.8.2
seaborn==0.13.0
plotly==5.18.0

# API & Production
fastapi==0.105.0
uvicorn==0.25.0
pydantic==2.5.0

# Data Sources
meteostat==1.6.5
requests==2.31.0

# File Formats
pyarrow==14.0.1

# Development
jupyter==1.0.0
notebook==7.0.6
ipykernel==6.27.1
ipywidgets==8.1.1

# Utilities
joblib==1.3.2
python-dotenv==1.0.0
tqdm==4.66.1
```

---

## 🔍 Análisis de Tamaño de Instalación

| Categoría | Paquetes | Tamaño Aproximado |
|-----------|----------|-------------------|
| TensorFlow + Keras | 2 | ~1.2 GB |
| Data Science (pandas, numpy, sklearn) | 4 | ~400 MB |
| Visualización (matplotlib, seaborn, plotly) | 3 | ~150 MB |
| API (FastAPI, uvicorn, pydantic) | 3 | ~50 MB |
| Jupyter + IPython | 4 | ~100 MB |
| Otros (meteostat, joblib, etc.) | 6 | ~100 MB |
| **TOTAL** | **22** | **~2 GB** |

---

## ⚡ Optimizaciones de Instalación

### Instalación Mínima (Solo API)
Si solo quieres correr la API (sin entrenar modelos):
```bash
pip install tensorflow==2.15.0 pandas==2.1.3 numpy==1.24.3 scikit-learn==1.3.2
pip install fastapi==0.105.0 uvicorn==0.25.0 pydantic==2.5.0
pip install joblib==1.3.2 pyarrow==14.0.1
```

### Instalación para Desarrollo (Todo)
```bash
pip install -r requirements.txt
```

### Instalación con GPU (CUDA)
```bash
pip install tensorflow[and-cuda]==2.15.0
pip install -r requirements.txt
```

---

## 🆚 Alternativas Consideradas

| Librería Actual | Alternativa | Por qué NO se usó |
|-----------------|-------------|-------------------|
| TensorFlow | PyTorch | Más verboso para RNNs, menos integrado con producción |
| Pandas | Polars | Aún en desarrollo, menos estable |
| FastAPI | Flask | Más lento, sin validación automática |
| Meteostat | OpenWeather | Requiere API key, límite de requests |
| Matplotlib | Bokeh | Más complejo para gráficos simples |
| Parquet | CSV | 10x más grande, sin compresión |

---

## 📊 Matriz de Compatibilidad

| Python | TensorFlow | Pandas | NumPy | Status |
|--------|------------|--------|-------|--------|
| 3.10 | 2.15.0 | 2.1.3 | 1.24.3 | ✅ Recomendado |
| 3.11 | 2.15.0 | 2.1.3 | 1.24.3 | ✅ Soportado |
| 3.12 | 2.15.0 | 2.1.3 | 1.24.3 | ✅ Soportado |
| 3.9 | 2.15.0 | 2.1.3 | 1.24.3 | ⚠️ Deprecado |
| 3.13 | ❌ | ❌ | ❌ | ❌ No compatible |

---

## 🔐 Seguridad y Licencias

| Librería | Licencia | Seguridad |
|----------|----------|-----------|
| TensorFlow | Apache 2.0 | ✅ Sin CVEs conocidos |
| Pandas | BSD 3-Clause | ✅ Seguro |
| NumPy | BSD | ✅ Seguro |
| FastAPI | MIT | ✅ Seguro |
| Meteostat | MIT | ✅ Seguro |
| Plotly | MIT | ✅ Seguro |

**Todas las licencias permiten uso comercial** ✅

---

## 📚 Recursos Adicionales

### Documentación Oficial
- TensorFlow: https://www.tensorflow.org/api_docs
- Pandas: https://pandas.pydata.org/docs/
- FastAPI: https://fastapi.tiangolo.com/
- Meteostat: https://dev.meteostat.net/python/

### Tutoriales Relevantes
- TensorFlow Time Series: https://www.tensorflow.org/tutorials/structured_data/time_series
- Keras LSTM Guide: https://keras.io/examples/timeseries/
- FastAPI Production: https://fastapi.tiangolo.com/deployment/

---

**Última actualización**: 28 de octubre de 2025  
**Mantenido por**: Equipo Predicción del Clima IAA
