"""
Módulo para crear ventanas (windows) de datos para modelos LSTM.
Implementa generación eficiente con tf.data.Dataset.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from typing import Tuple, Optional


class WindowGenerator:
    """
    Generador de ventanas de series temporales para LSTM.
    
    Crea secuencias (X, y) donde:
    - X: ventana de lookback pasos pasados (features)
    - y: horizonte de predicción (target)
    """
    
    def __init__(
        self,
        lookback: int = 72,
        horizon: int = 24,
        stride: int = 1,
        batch_size: int = 64,
        target_columns: Optional[list] = None
    ):
        """
        Inicializa el generador de ventanas.
        
        Args:
            lookback: Número de pasos pasados a usar como entrada
            horizon: Número de pasos futuros a predecir
            stride: Paso entre ventanas consecutivas
            batch_size: Tamaño de lote para entrenamiento
            target_columns: Columnas objetivo a predecir (None = todas)
        """
        self.lookback = lookback
        self.horizon = horizon
        self.stride = stride
        self.batch_size = batch_size
        self.target_columns = target_columns
        
        print(f"🪟 WindowGenerator creado:")
        print(f"   Lookback: {lookback} pasos")
        print(f"   Horizon: {horizon} pasos")
        print(f"   Stride: {stride}")
        print(f"   Batch size: {batch_size}")
    
    def create_windows_numpy(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Crea ventanas usando NumPy (método básico).
        
        Args:
            data: Array de features (n_samples, n_features)
            labels: Array de targets (opcional, usa data si None)
            
        Returns:
            Tupla (X, y) donde:
                X: (n_windows, lookback, n_features)
                y: (n_windows, horizon, n_targets)
        """
        if labels is None:
            labels = data
        
        X, y = [], []
        
        for i in range(0, len(data) - self.lookback - self.horizon + 1, self.stride):
            # Ventana de entrada
            X.append(data[i : i + self.lookback])
            
            # Ventana de salida (target)
            y.append(labels[i + self.lookback : i + self.lookback + self.horizon])
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"   ✅ Ventanas creadas: X={X.shape}, y={y.shape}")
        
        return X, y
    
    def create_dataset_from_dataframe(
        self,
        df: pd.DataFrame,
        feature_columns: list,
        target_columns: Optional[list] = None,
        shuffle: bool = False,
        seed: int = 42
    ) -> tf.data.Dataset:
        """
        Crea tf.data.Dataset desde DataFrame (más eficiente).
        
        Args:
            df: DataFrame con datos
            feature_columns: Columnas a usar como features
            target_columns: Columnas objetivo (None = usar feature_columns)
            shuffle: Si barajear el dataset
            seed: Semilla para reproducibilidad
            
        Returns:
            tf.data.Dataset preparado para entrenamiento
        """
        if target_columns is None:
            target_columns = feature_columns
        
        # Extraer arrays
        features = df[feature_columns].values.astype(np.float32)
        targets = df[target_columns].values.astype(np.float32)
        
        # Crear ventanas
        X, y = self.create_windows_numpy(features, targets)
        
        # Crear dataset de TensorFlow
        dataset = tf.data.Dataset.from_tensor_slices((X, y))
        
        # Shuffle si se requiere
        if shuffle:
            dataset = dataset.shuffle(
                buffer_size=len(X),
                seed=seed,
                reshuffle_each_iteration=True
            )
        
        # Batching
        dataset = dataset.batch(self.batch_size)
        
        # Prefetch para optimización
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        print(f"   📦 Dataset creado: {len(X)} ventanas, {len(X)//self.batch_size} batches")
        
        return dataset
    
    def create_dataset_keras(
        self,
        data: np.ndarray,
        targets: Optional[np.ndarray] = None,
        shuffle: bool = False,
        seed: int = 42
    ) -> tf.data.Dataset:
        """
        Crea dataset usando la función de Keras (alternativa).
        
        Args:
            data: Array de datos (n_samples, n_features)
            targets: Array de targets (opcional)
            shuffle: Si barajear
            seed: Semilla
            
        Returns:
            tf.data.Dataset
        """
        from tensorflow.keras.preprocessing import timeseries_dataset_from_array
        
        if targets is None:
            targets = data
        
        # Calcular índices válidos
        # Necesitamos lookback puntos antes y horizon después
        sequence_length = self.lookback
        
        dataset = timeseries_dataset_from_array(
            data=data,
            targets=targets,
            sequence_length=sequence_length,
            sequence_stride=self.stride,
            sampling_rate=1,
            batch_size=self.batch_size,
            shuffle=shuffle,
            seed=seed
        )
        
        # Modificar para incluir el horizonte de predicción
        def adjust_targets(inputs, labels):
            # inputs: (batch, lookback, features)
            # Necesitamos crear targets de (batch, horizon, targets)
            return inputs, labels[:, :self.horizon]
        
        # dataset = dataset.map(adjust_targets)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        print(f"   📦 Dataset Keras creado")
        
        return dataset
    
    def split_train_val_test(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Divide datos en train/val/test de forma cronológica.
        
        Args:
            df: DataFrame completo
            train_ratio: Proporción de entrenamiento
            val_ratio: Proporción de validación
            test_ratio: Proporción de prueba
            
        Returns:
            Tupla (train_df, val_df, test_df)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Las proporciones deben sumar 1.0"
        
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]
        
        print(f"\n📊 División temporal:")
        print(f"   Train: {len(train_df)} ({len(train_df)/n*100:.1f}%)")
        print(f"   Val:   {len(val_df)} ({len(val_df)/n*100:.1f}%)")
        print(f"   Test:  {len(test_df)} ({len(test_df)/n*100:.1f}%)")
        print(f"\n   Train range: {train_df.index.min()} → {train_df.index.max()}")
        print(f"   Val range:   {val_df.index.min()} → {val_df.index.max()}")
        print(f"   Test range:  {test_df.index.min()} → {test_df.index.max()}")
        
        return train_df, val_df, test_df
    
    def prepare_datasets(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_columns: list,
        target_columns: Optional[list] = None,
        shuffle_train: bool = False,
        seed: int = 42
    ) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Prepara datasets de train/val/test completos.
        
        Args:
            train_df, val_df, test_df: DataFrames de cada split
            feature_columns: Columnas de features
            target_columns: Columnas objetivo
            shuffle_train: Si barajear el set de entrenamiento
            seed: Semilla para reproducibilidad
            
        Returns:
            Tupla (train_dataset, val_dataset, test_dataset)
        """
        print("\n🔄 Preparando datasets...")
        
        print("\n  Train:")
        train_ds = self.create_dataset_from_dataframe(
            train_df,
            feature_columns,
            target_columns,
            shuffle=shuffle_train,
            seed=seed
        )
        
        print("\n  Validation:")
        val_ds = self.create_dataset_from_dataframe(
            val_df,
            feature_columns,
            target_columns,
            shuffle=False
        )
        
        print("\n  Test:")
        test_ds = self.create_dataset_from_dataframe(
            test_df,
            feature_columns,
            target_columns,
            shuffle=False
        )
        
        return train_ds, val_ds, test_ds


def create_simple_windows(
    data: np.ndarray,
    lookback: int,
    horizon: int = 1,
    stride: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Función helper para crear ventanas simples.
    
    Args:
        data: Array de datos
        lookback: Pasos pasados
        horizon: Pasos futuros
        stride: Paso entre ventanas
        
    Returns:
        Tupla (X, y)
    """
    wg = WindowGenerator(lookback, horizon, stride)
    return wg.create_windows_numpy(data)


if __name__ == "__main__":
    # Ejemplo de uso
    print("Ejemplo de WindowGenerator")
    
    # Generar datos sintéticos
    n_samples = 1000
    n_features = 3
    
    data = np.random.randn(n_samples, n_features).astype(np.float32)
    
    # Crear generador
    wg = WindowGenerator(lookback=24, horizon=12, stride=1, batch_size=32)
    
    # Crear ventanas
    X, y = wg.create_windows_numpy(data)
    
    print(f"\nForma de X: {X.shape}")  # (n_windows, lookback, n_features)
    print(f"Forma de y: {y.shape}")    # (n_windows, horizon, n_features)
