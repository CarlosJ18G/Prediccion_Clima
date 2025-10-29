"""
API REST con FastAPI para servir predicciones meteorológicas.
Endpoints: /health, /predict, /retrain (opcional)
"""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import numpy as np
import pandas as pd
from datetime import datetime
import os

# Importar módulos locales
try:
    from predict import WeatherPredictor
    from data import WeatherDataLoader
except ImportError:
    # Si se ejecuta desde raíz
    import sys
    sys.path.append('src')
    from predict import WeatherPredictor
    from data import WeatherDataLoader


# Configuración
MODEL_PATH = os.environ.get('MODEL_PATH', 'models/best_model')
SCALER_PATH = os.environ.get('SCALER_PATH', 'models/scaler.pkl')

# Inicializar app
app = FastAPI(
    title="Medellín Weather Prediction API",
    description="API para predicción meteorológica usando LSTM",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modelo global (cargado al iniciar)
predictor: Optional[WeatherPredictor] = None


# Modelos Pydantic
class PredictionRequest(BaseModel):
    """Request para predicción."""
    
    sequence: List[List[float]] = Field(
        ...,
        description="Secuencia de entrada (lookback, features)",
        example=[[20.5, 65.0, 0.0], [21.0, 63.0, 0.0]]
    )
    horizon: Optional[int] = Field(
        24,
        description="Horizonte de predicción (pasos)",
        ge=1,
        le=168
    )
    inverse_scale: bool = Field(
        True,
        description="Si des-escalar las predicciones"
    )


class PredictionResponse(BaseModel):
    """Response de predicción."""
    
    predictions: List[List[float]]
    timestamp: str
    horizon: int
    message: str = "Prediction successful"


class HealthResponse(BaseModel):
    """Response de health check."""
    
    status: str
    model_loaded: bool
    scaler_loaded: bool
    timestamp: str


# Dependency para cargar modelo
def get_predictor() -> WeatherPredictor:
    """Dependency injection para el predictor."""
    global predictor
    
    if predictor is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(
                status_code=503,
                detail=f"Modelo no encontrado en {MODEL_PATH}"
            )
        
        try:
            predictor = WeatherPredictor(
                model_path=MODEL_PATH,
                scaler_path=SCALER_PATH if os.path.exists(SCALER_PATH) else None
            )
        except Exception as e:
            raise HTTPException(
                status_code=503,
                detail=f"Error al cargar modelo: {str(e)}"
            )
    
    return predictor


# Endpoints
@app.get("/", tags=["Root"])
async def root():
    """Endpoint raíz."""
    return {
        "message": "Medellín Weather Prediction API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check del servicio."""
    global predictor
    
    return HealthResponse(
        status="healthy" if predictor is not None else "initializing",
        model_loaded=predictor is not None,
        scaler_loaded=predictor.scaler is not None if predictor else False,
        timestamp=datetime.now().isoformat()
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(
    request: PredictionRequest,
    pred: WeatherPredictor = Depends(get_predictor)
):
    """
    Realiza una predicción meteorológica.
    
    - **sequence**: Secuencia de entrada (lista de listas)
    - **horizon**: Horizonte de predicción (opcional, por defecto del modelo)
    - **inverse_scale**: Si des-escalar las predicciones
    """
    try:
        # Convertir a numpy array
        input_sequence = np.array(request.sequence, dtype=np.float32)
        
        # Validar forma
        if input_sequence.ndim != 2:
            raise HTTPException(
                status_code=400,
                detail=f"Sequence debe ser 2D (lookback, features), recibido: {input_sequence.shape}"
            )
        
        # Predecir
        predictions = pred.predict(
            input_sequence,
            inverse_scale=request.inverse_scale
        )
        
        # Convertir a lista para JSON
        predictions_list = predictions.tolist()
        
        return PredictionResponse(
            predictions=predictions_list,
            timestamp=datetime.now().isoformat(),
            horizon=len(predictions_list),
            message="Prediction successful"
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error en predicción: {str(e)}"
        )


@app.post("/predict/iterative", response_model=PredictionResponse, tags=["Prediction"])
async def predict_iterative(
    request: PredictionRequest,
    pred: WeatherPredictor = Depends(get_predictor)
):
    """
    Predicción iterativa: usa predicciones previas como entrada.
    
    - **sequence**: Secuencia inicial
    - **horizon**: Número de pasos a predecir
    - **inverse_scale**: Si des-escalar
    """
    try:
        input_sequence = np.array(request.sequence, dtype=np.float32)
        
        predictions = pred.predict_iterative(
            initial_sequence=input_sequence,
            n_steps=request.horizon,
            inverse_scale=request.inverse_scale
        )
        
        return PredictionResponse(
            predictions=predictions.tolist(),
            timestamp=datetime.now().isoformat(),
            horizon=len(predictions),
            message="Iterative prediction successful"
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error en predicción iterativa: {str(e)}"
        )


@app.get("/model/info", tags=["Model"])
async def model_info(pred: WeatherPredictor = Depends(get_predictor)):
    """Información del modelo cargado."""
    
    model_summary = []
    pred.model.summary(print_fn=lambda x: model_summary.append(x))
    
    return {
        "model_name": pred.model.name,
        "total_params": pred.model.count_params(),
        "input_shape": str(pred.model.input_shape),
        "output_shape": str(pred.model.output_shape),
        "scaler_available": pred.scaler is not None,
        "model_summary": "\n".join(model_summary[:20])  # Primeras 20 líneas
    }


# Endpoint de reentrenamiento (opcional, protegido)
@app.post("/retrain", tags=["Admin"])
async def retrain_model(
    api_key: str,
    start_date: str,
    end_date: str
):
    """
    Reentrenar modelo con nuevos datos.
    
    ⚠️  ENDPOINT PROTEGIDO - Requiere API key.
    
    - **api_key**: Clave de autenticación
    - **start_date**: Fecha inicial (YYYY-MM-DD)
    - **end_date**: Fecha final (YYYY-MM-DD)
    """
    # Validar API key (en producción usar algo más robusto)
    ADMIN_API_KEY = os.environ.get('ADMIN_API_KEY', 'change-me')
    
    if api_key != ADMIN_API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    
    # Aquí iría la lógica de reentrenamiento
    # Por ahora solo un placeholder
    
    return {
        "message": "Retraining scheduled",
        "start_date": start_date,
        "end_date": end_date,
        "status": "pending"
    }


# Inicialización al arrancar
@app.on_event("startup")
async def startup_event():
    """Evento de inicio: cargar modelo."""
    print("🚀 Iniciando API...")
    
    try:
        get_predictor()
        print("✅ Modelo cargado exitosamente")
    except Exception as e:
        print(f"⚠️  Advertencia: No se pudo cargar el modelo: {e}")
        print("   La API arrancará, pero /predict fallará hasta que se cargue un modelo")


@app.on_event("shutdown")
async def shutdown_event():
    """Evento de cierre."""
    print("👋 Cerrando API...")


if __name__ == "__main__":
    import uvicorn
    
    # Configuración desde variables de entorno
    HOST = os.environ.get('API_HOST', '0.0.0.0')
    PORT = int(os.environ.get('API_PORT', '8000'))
    
    print(f"\n{'='*60}")
    print("🌦️  MEDELLÍN WEATHER PREDICTION API")
    print(f"{'='*60}")
    print(f"Host: {HOST}")
    print(f"Port: {PORT}")
    print(f"Docs: http://{HOST}:{PORT}/docs")
    print(f"{'='*60}\n")
    
    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info"
    )
