"""
Módulo para ingeniería de features y transformaciones.
Incluye features temporales, lags, rolling stats y escalado persistente.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
import joblib
from typing import Tuple, List, Optional


class FeatureEngineer:
    """Clase para generar features temporales y transformaciones."""
    
    def __init__(self, scaler_type: str = 'standard'):
        """
        Inicializa el ingeniero de features.
        
        Args:
            scaler_type: Tipo de scaler ('standard' o 'robust')
        """
        if scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif scaler_type == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError("scaler_type debe ser 'standard' o 'robust'")
        
        self.scaler_fitted = False
        self.feature_columns = None
    
    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Añade features temporales derivadas del índice temporal.
        
        Args:
            df: DataFrame con índice de tiempo
            
        Returns:
            DataFrame con features temporales añadidas
        """
        print("🕐 Añadiendo features temporales...")
        
        df_feat = df.copy()
        
        # Features básicas
        df_feat['hour'] = df_feat.index.hour
        df_feat['day_of_week'] = df_feat.index.dayofweek
        df_feat['day_of_month'] = df_feat.index.day
        df_feat['month'] = df_feat.index.month
        df_feat['day_of_year'] = df_feat.index.dayofyear
        
        # Features cíclicas (sin/cos para capturar periodicidad)
        # Hora del día (24h)
        df_feat['hour_sin'] = np.sin(2 * np.pi * df_feat['hour'] / 24)
        df_feat['hour_cos'] = np.cos(2 * np.pi * df_feat['hour'] / 24)
        
        # Día de la semana (7 días)
        df_feat['day_sin'] = np.sin(2 * np.pi * df_feat['day_of_week'] / 7)
        df_feat['day_cos'] = np.cos(2 * np.pi * df_feat['day_of_week'] / 7)
        
        # Mes del año (12 meses)
        df_feat['month_sin'] = np.sin(2 * np.pi * df_feat['month'] / 12)
        df_feat['month_cos'] = np.cos(2 * np.pi * df_feat['month'] / 12)
        
        # Día del año (365 días - aproximado)
        df_feat['doy_sin'] = np.sin(2 * np.pi * df_feat['day_of_year'] / 365)
        df_feat['doy_cos'] = np.cos(2 * np.pi * df_feat['day_of_year'] / 365)
        
        # Features categóricas útiles
        df_feat['is_weekend'] = (df_feat['day_of_week'] >= 5).astype(int)
        df_feat['is_night'] = ((df_feat['hour'] >= 22) | (df_feat['hour'] <= 6)).astype(int)
        
        print(f"   ✅ {len([c for c in df_feat.columns if c not in df.columns])} features temporales añadidas")
        
        return df_feat
    
    def add_lag_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        lags: List[int] = [1, 6, 12, 24]
    ) -> pd.DataFrame:
        """
        Añade features de lags (valores pasados).
        
        Args:
            df: DataFrame
            columns: Columnas para las que crear lags
            lags: Lista de lags a crear (en horas)
            
        Returns:
            DataFrame con lags añadidos
        """
        print(f"⏮️  Añadiendo lags {lags} para {len(columns)} variables...")
        
        df_lag = df.copy()
        
        for col in columns:
            if col not in df.columns:
                print(f"   ⚠️  Columna {col} no encontrada, omitiendo...")
                continue
                
            for lag in lags:
                df_lag[f'{col}_lag{lag}'] = df[col].shift(lag)
        
        print(f"   ✅ {len(columns) * len(lags)} features de lag añadidas")
        
        return df_lag
    
    def add_rolling_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        windows: List[int] = [6, 12, 24]
    ) -> pd.DataFrame:
        """
        Añade estadísticas de ventanas móviles (rolling).
        
        Args:
            df: DataFrame
            columns: Columnas para calcular rolling stats
            windows: Tamaños de ventana (en horas)
            
        Returns:
            DataFrame con rolling features
        """
        print(f"📊 Añadiendo rolling stats (ventanas: {windows})...")
        
        df_roll = df.copy()
        
        for col in columns:
            if col not in df.columns:
                continue
                
            for window in windows:
                # Media móvil
                df_roll[f'{col}_roll_mean_{window}h'] = (
                    df[col].rolling(window=window, min_periods=1).mean()
                )
                
                # Desviación estándar móvil
                df_roll[f'{col}_roll_std_{window}h'] = (
                    df[col].rolling(window=window, min_periods=1).std()
                )
                
                # Mín y máx móvil
                df_roll[f'{col}_roll_min_{window}h'] = (
                    df[col].rolling(window=window, min_periods=1).min()
                )
                df_roll[f'{col}_roll_max_{window}h'] = (
                    df[col].rolling(window=window, min_periods=1).max()
                )
        
        print(f"   ✅ {len(columns) * len(windows) * 4} rolling features añadidas")
        
        return df_roll
    
    def impute_missing(
        self,
        df: pd.DataFrame,
        method: str = 'ffill',
        limit: int = 3
    ) -> pd.DataFrame:
        """
        Imputa valores faltantes.
        
        Args:
            df: DataFrame con valores faltantes
            method: Método de imputación ('ffill', 'interpolate', 'mean')
            limit: Límite de valores consecutivos a imputar
            
        Returns:
            DataFrame imputado
        """
        print(f"🔧 Imputando valores faltantes (método: {method})...")
        
        df_imp = df.copy()
        missing_before = df_imp.isnull().sum().sum()
        
        if method == 'ffill':
            # Forward fill con límite
            df_imp = df_imp.fillna(method='ffill', limit=limit)
            # Backward fill para los primeros valores
            df_imp = df_imp.fillna(method='bfill', limit=limit)
            
        elif method == 'interpolate':
            # Interpolación lineal
            df_imp = df_imp.interpolate(method='linear', limit=limit)
            # Fill remanentes con ffill/bfill
            df_imp = df_imp.fillna(method='ffill', limit=limit)
            df_imp = df_imp.fillna(method='bfill', limit=limit)
            
        elif method == 'mean':
            # Imputar con media de cada columna
            df_imp = df_imp.fillna(df_imp.mean())
        
        else:
            raise ValueError(f"Método '{method}' no soportado")
        
        missing_after = df_imp.isnull().sum().sum()
        
        print(f"   ✅ Valores faltantes: {missing_before} → {missing_after}")
        
        if missing_after > 0:
            print(f"   ⚠️  Aún quedan {missing_after} valores faltantes")
            # Última pasada: rellenar con 0
            df_imp = df_imp.fillna(0)
        
        return df_imp
    
    def fit_scaler(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> 'FeatureEngineer':
        """
        Ajusta el scaler a los datos de entrenamiento.
        
        Args:
            df: DataFrame de entrenamiento
            columns: Columnas a escalar (None = todas numéricas)
            
        Returns:
            Self para encadenamiento
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        self.feature_columns = columns
        
        print(f"📏 Ajustando scaler a {len(columns)} columnas...")
        
        self.scaler.fit(df[columns])
        self.scaler_fitted = True
        
        print(f"   ✅ Scaler ajustado")
        
        return self
    
    def transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Transforma datos usando el scaler ajustado.
        
        Args:
            df: DataFrame a transformar
            columns: Columnas a escalar (debe coincidir con fit)
            
        Returns:
            DataFrame escalado
        """
        if not self.scaler_fitted:
            raise ValueError("Scaler no ajustado. Llama a fit_scaler() primero.")
        
        if columns is None:
            columns = self.feature_columns
        
        df_scaled = df.copy()
        df_scaled[columns] = self.scaler.transform(df[columns])
        
        return df_scaled
    
    def inverse_transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Revierte el escalado.
        
        Args:
            df: DataFrame escalado
            columns: Columnas a des-escalar
            
        Returns:
            DataFrame en escala original
        """
        if not self.scaler_fitted:
            raise ValueError("Scaler no ajustado.")
        
        if columns is None:
            columns = self.feature_columns
        
        df_original = df.copy()
        df_original[columns] = self.scaler.inverse_transform(df[columns])
        
        return df_original
    
    def save_scaler(self, filepath: str) -> None:
        """
        Guarda el scaler ajustado.
        
        Args:
            filepath: Ruta donde guardar el scaler
        """
        if not self.scaler_fitted:
            raise ValueError("Scaler no ajustado.")
        
        scaler_data = {
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'scaler_type': type(self.scaler).__name__
        }
        
        joblib.dump(scaler_data, filepath)
        print(f"💾 Scaler guardado en: {filepath}")
    
    def load_scaler(self, filepath: str) -> 'FeatureEngineer':
        """
        Carga un scaler guardado.
        
        Args:
            filepath: Ruta del scaler guardado
            
        Returns:
            Self para encadenamiento
        """
        scaler_data = joblib.load(filepath)
        
        self.scaler = scaler_data['scaler']
        self.feature_columns = scaler_data['feature_columns']
        self.scaler_fitted = True
        
        print(f"📂 Scaler cargado desde: {filepath}")
        print(f"   Tipo: {scaler_data['scaler_type']}")
        print(f"   Features: {len(self.feature_columns)}")
        
        return self


def create_feature_pipeline(
    df: pd.DataFrame,
    target_columns: List[str],
    add_time: bool = True,
    add_lags: bool = True,
    add_rolling: bool = True,
    impute_method: str = 'interpolate'
) -> Tuple[pd.DataFrame, FeatureEngineer]:
    """
    Pipeline completo de ingeniería de features.
    
    Args:
        df: DataFrame original
        target_columns: Columnas objetivo para lags y rolling
        add_time: Añadir features temporales
        add_lags: Añadir lags
        add_rolling: Añadir rolling stats
        impute_method: Método de imputación
        
    Returns:
        Tupla (DataFrame con features, FeatureEngineer con scaler)
    """
    print("\n" + "="*60)
    print("🔧 PIPELINE DE FEATURE ENGINEERING")
    print("="*60 + "\n")
    
    engineer = FeatureEngineer()
    df_feat = df.copy()
    
    # 1. Features temporales
    if add_time:
        df_feat = engineer.add_time_features(df_feat)
    
    # 2. Lags
    if add_lags:
        df_feat = engineer.add_lag_features(
            df_feat,
            columns=target_columns,
            lags=[1, 6, 12, 24]
        )
    
    # 3. Rolling stats
    if add_rolling:
        df_feat = engineer.add_rolling_features(
            df_feat,
            columns=target_columns,
            windows=[6, 12, 24]
        )
    
    # 4. Imputación
    df_feat = engineer.impute_missing(df_feat, method=impute_method)
    
    print("\n" + "="*60)
    print(f"✅ Pipeline completado: {len(df.columns)} → {len(df_feat.columns)} columnas")
    print("="*60 + "\n")
    
    return df_feat, engineer


if __name__ == "__main__":
    # Ejemplo de uso
    print("Ejemplo de uso de FeatureEngineer")
