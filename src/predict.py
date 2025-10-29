"""
Módulo para realizar predicciones con modelos entrenados.
Soporta predicciones iterativas y multi-step directas.
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import joblib
from typing import Tuple, Optional, List


class WeatherPredictor:
    """Clase para hacer predicciones meteorológicas."""
    
    def __init__(
        self,
        model_path: str,
        scaler_path: Optional[str] = None
    ):
        """
        Inicializa el predictor.
        
        Args:
            model_path: Path del modelo guardado
            scaler_path: Path del scaler (opcional)
        """
        self.model = keras.models.load_model(model_path)
        self.scaler = None
        self.scaler_data = None
        
        if scaler_path and os.path.exists(scaler_path):
            self.scaler_data = joblib.load(scaler_path)
            self.scaler = self.scaler_data['scaler']
        
        print(f"🤖 Modelo cargado desde: {model_path}")
        if self.scaler:
            print(f"📏 Scaler cargado desde: {scaler_path}")
    
    def predict(
        self,
        input_sequence: np.ndarray,
        inverse_scale: bool = True
    ) -> np.ndarray:
        """
        Realiza una predicción.
        
        Args:
            input_sequence: Secuencia de entrada (lookback, features)
            inverse_scale: Si aplicar inverse_transform al resultado
            
        Returns:
            Predicción (horizon, features)
        """
        # Asegurar forma correcta (batch, lookback, features)
        if input_sequence.ndim == 2:
            input_sequence = np.expand_dims(input_sequence, axis=0)
        
        # Predicción
        prediction = self.model.predict(input_sequence, verbose=0)
        
        # Si es un solo batch, quitar dimensión
        if prediction.shape[0] == 1:
            prediction = prediction[0]
        
        # Inverse scaling
        if inverse_scale and self.scaler is not None:
            # Reshape para scaler
            original_shape = prediction.shape
            prediction_2d = prediction.reshape(-1, prediction.shape[-1])
            prediction_2d = self.scaler.inverse_transform(prediction_2d)
            prediction = prediction_2d.reshape(original_shape)
        
        return prediction
    
    def predict_iterative(
        self,
        initial_sequence: np.ndarray,
        n_steps: int,
        inverse_scale: bool = True
    ) -> np.ndarray:
        """
        Predicción iterativa: usa predicciones previas como entrada.
        
        Args:
            initial_sequence: Secuencia inicial (lookback, features)
            n_steps: Número de pasos a predecir
            inverse_scale: Si des-escalar resultados
            
        Returns:
            Predicciones (n_steps, features)
        """
        predictions = []
        current_sequence = initial_sequence.copy()
        
        for _ in range(n_steps):
            # Predecir siguiente paso
            pred = self.predict(current_sequence, inverse_scale=False)
            
            # Tomar solo el primer paso de la predicción
            next_step = pred[0] if pred.ndim == 2 else pred[0, 0]
            predictions.append(next_step)
            
            # Actualizar secuencia: quitar el primero, agregar predicción
            current_sequence = np.roll(current_sequence, -1, axis=0)
            current_sequence[-1] = next_step
        
        predictions = np.array(predictions)
        
        # Inverse scaling
        if inverse_scale and self.scaler is not None:
            predictions = self.scaler.inverse_transform(predictions)
        
        return predictions
    
    def predict_direct(
        self,
        input_sequence: np.ndarray,
        inverse_scale: bool = True
    ) -> np.ndarray:
        """
        Predicción directa multi-step (el modelo predice todo el horizonte).
        
        Args:
            input_sequence: Secuencia de entrada
            inverse_scale: Si des-escalar
            
        Returns:
            Predicciones completas del horizonte
        """
        return self.predict(input_sequence, inverse_scale=inverse_scale)
    
    def evaluate(
        self,
        test_dataset: tf.data.Dataset
    ) -> dict:
        """
        Evalúa el modelo en un dataset de prueba.
        
        Args:
            test_dataset: Dataset de prueba
            
        Returns:
            Diccionario con métricas
        """
        results = self.model.evaluate(test_dataset, return_dict=True, verbose=1)
        
        print("\n📊 Evaluación en test set:")
        for metric, value in results.items():
            print(f"   {metric}: {value:.6f}")
        
        return results
    
    def predict_from_dataframe(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        lookback: int,
        inverse_scale: bool = True
    ) -> pd.DataFrame:
        """
        Realiza predicciones desde un DataFrame.
        
        Args:
            df: DataFrame con datos
            feature_columns: Columnas de features
            lookback: Tamaño de la ventana de entrada
            inverse_scale: Si des-escalar
            
        Returns:
            DataFrame con predicciones
        """
        # Tomar últimos lookback pasos
        last_sequence = df[feature_columns].iloc[-lookback:].values
        
        # Predecir
        prediction = self.predict(last_sequence, inverse_scale=inverse_scale)
        
        # Crear DataFrame con predicciones
        pred_df = pd.DataFrame(
            prediction,
            columns=[f'pred_{col}' for col in feature_columns[:prediction.shape[1]]]
        )
        
        # Agregar índice temporal
        if isinstance(df.index, pd.DatetimeIndex):
            last_time = df.index[-1]
            freq = pd.infer_freq(df.index) or 'H'
            pred_df.index = pd.date_range(
                start=last_time,
                periods=len(prediction) + 1,
                freq=freq
            )[1:]
        
        return pred_df


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> dict:
    """
    Calcula métricas de evaluación.
    
    Args:
        y_true: Valores reales
        y_pred: Predicciones
        
    Returns:
        Diccionario con métricas
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    # Aplanar si es necesario
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    mse = mean_squared_error(y_true_flat, y_pred_flat)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true_flat, y_pred_flat)
    
    # MAPE (Mean Absolute Percentage Error)
    # Evitar división por cero
    mask = y_true_flat != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true_flat[mask] - y_pred_flat[mask]) / y_true_flat[mask])) * 100
    else:
        mape = np.nan
    
    metrics = {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2,
        'MAPE': mape
    }
    
    return metrics


def baseline_persistence(
    test_data: np.ndarray,
    horizon: int = 1
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Baseline de persistencia: y_t+h = y_t.
    
    Args:
        test_data: Datos de prueba
        horizon: Horizonte de predicción
        
    Returns:
        Tupla (y_true, y_pred, metrics)
    """
    # Predicción: repetir último valor
    y_true = test_data[horizon:]
    y_pred = test_data[:-horizon]
    
    metrics = calculate_metrics(y_true, y_pred)
    
    print("\n📊 Baseline (Persistencia):")
    for metric, value in metrics.items():
        print(f"   {metric}: {value:.6f}")
    
    return y_true, y_pred, metrics


if __name__ == "__main__":
    print("Módulo de predicción listo")
    print("Uso:")
    print("  predictor = WeatherPredictor(model_path, scaler_path)")
    print("  predictions = predictor.predict(input_sequence)")
