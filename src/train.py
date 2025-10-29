"""
Script de entrenamiento con callbacks y configuración reproducible.
Soporta argumentos CLI para experimentación.
"""

import os
import argparse
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras

# Fijar seeds para reproducibilidad
def set_seeds(seed: int = 42):
    """Fija seeds para reproducibilidad."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"🌱 Seeds fijadas: {seed}")
    print("   ⚠️  Nota: Determinismo completo no garantizado en GPU")


def get_callbacks(
    model_name: str,
    patience: int = 8,
    lr_patience: int = 5,
    checkpoint_dir: str = "../models",
    tensorboard_dir: str = "../logs"
) -> list:
    """
    Crea callbacks para entrenamiento.
    
    Args:
        model_name: Nombre del modelo para guardar
        patience: Paciencia para EarlyStopping
        lr_patience: Paciencia para ReduceLROnPlateau
        checkpoint_dir: Directorio para checkpoints
        tensorboard_dir: Directorio para logs de TensorBoard
        
    Returns:
        Lista de callbacks
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    callbacks = [
        # Early stopping
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1,
            mode='min'
        ),
        
        # Model checkpoint
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, f'{model_name}_{timestamp}_best.keras'),
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
            mode='min'
        ),
        
        # Reduce learning rate on plateau
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=lr_patience,
            min_lr=1e-7,
            verbose=1,
            mode='min'
        ),
        
        # TensorBoard
        keras.callbacks.TensorBoard(
            log_dir=os.path.join(tensorboard_dir, f'{model_name}_{timestamp}'),
            histogram_freq=1,
            write_graph=True,
            update_freq='epoch'
        ),
        
        # CSV Logger
        keras.callbacks.CSVLogger(
            os.path.join(checkpoint_dir, f'{model_name}_{timestamp}_history.csv')
        )
    ]
    
    print(f"\n📋 Callbacks configurados:")
    print(f"   - EarlyStopping (patience={patience})")
    print(f"   - ModelCheckpoint → {checkpoint_dir}")
    print(f"   - ReduceLROnPlateau (patience={lr_patience})")
    print(f"   - TensorBoard → {tensorboard_dir}")
    
    return callbacks


def train_model(
    model: keras.Model,
    train_dataset: tf.data.Dataset,
    val_dataset: tf.data.Dataset,
    epochs: int = 100,
    callbacks: Optional[list] = None,
    verbose: int = 1
) -> keras.callbacks.History:
    """
    Entrena el modelo.
    
    Args:
        model: Modelo Keras a entrenar
        train_dataset: Dataset de entrenamiento
        val_dataset: Dataset de validación
        epochs: Número de épocas
        callbacks: Lista de callbacks
        verbose: Nivel de verbosidad
        
    Returns:
        Historia del entrenamiento
    """
    print(f"\n{'='*60}")
    print(f"🚀 ENTRENAMIENTO INICIADO")
    print(f"{'='*60}")
    print(f"Modelo: {model.name}")
    print(f"Épocas: {epochs}")
    print(f"Parámetros: {model.count_params():,}")
    print(f"{'='*60}\n")
    
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=callbacks,
        verbose=verbose
    )
    
    print(f"\n{'='*60}")
    print(f"✅ ENTRENAMIENTO COMPLETADO")
    print(f"{'='*60}")
    
    # Resumen final
    best_epoch = np.argmin(history.history['val_loss']) + 1
    best_val_loss = np.min(history.history['val_loss'])
    
    print(f"Mejor época: {best_epoch}")
    print(f"Mejor val_loss: {best_val_loss:.6f}")
    
    if 'val_mae' in history.history:
        best_val_mae = history.history['val_mae'][best_epoch - 1]
        print(f"MAE en mejor época: {best_val_mae:.6f}")
    
    return history


def save_model_and_artifacts(
    model: keras.Model,
    model_name: str,
    history: keras.callbacks.History,
    save_dir: str = "../models"
) -> Dict[str, str]:
    """
    Guarda modelo y artefactos de entrenamiento.
    
    Args:
        model: Modelo entrenado
        model_name: Nombre del modelo
        history: Historia del entrenamiento
        save_dir: Directorio para guardar
        
    Returns:
        Diccionario con paths de archivos guardados
    """
    os.makedirs(save_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_name = f"{model_name}_{timestamp}"
    
    paths = {}
    
    # Guardar modelo completo
    model_path = os.path.join(save_dir, f"{base_name}_final")
    model.save(model_path)
    paths['model'] = model_path
    
    # Guardar solo pesos (más ligero)
    weights_path = os.path.join(save_dir, f"{base_name}_weights.h5")
    model.save_weights(weights_path)
    paths['weights'] = weights_path
    
    # Guardar historia como numpy
    history_path = os.path.join(save_dir, f"{base_name}_history.npz")
    np.savez(history_path, **history.history)
    paths['history'] = history_path
    
    print(f"\n💾 Modelo y artefactos guardados:")
    for key, path in paths.items():
        print(f"   {key}: {path}")
    
    return paths


def main():
    """Función principal con CLI."""
    parser = argparse.ArgumentParser(
        description='Entrenamiento de modelos LSTM para predicción meteorológica'
    )
    
    # Argumentos del modelo
    parser.add_argument('--model-type', type=str, default='lstm_simple',
                        choices=['lstm_simple', 'lstm_stacked', 'gru', 
                                'cnn_lstm', 'bidirectional', 'lstm_attention'],
                        help='Tipo de modelo a entrenar')
    parser.add_argument('--units', type=int, nargs='+', default=[64],
                        help='Unidades por capa LSTM')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='Tasa de dropout')
    
    # Argumentos de datos
    parser.add_argument('--lookback', type=int, default=72,
                        help='Pasos pasados a usar (lookback)')
    parser.add_argument('--horizon', type=int, default=24,
                        help='Pasos futuros a predecir (horizon)')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Tamaño de batch')
    
    # Argumentos de entrenamiento
    parser.add_argument('--epochs', type=int, default=100,
                        help='Número de épocas')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--patience', type=int, default=8,
                        help='Paciencia para early stopping')
    
    # Otros
    parser.add_argument('--seed', type=int, default=42,
                        help='Semilla para reproducibilidad')
    parser.add_argument('--model-dir', type=str, default='../models',
                        help='Directorio para guardar modelos')
    parser.add_argument('--log-dir', type=str, default='../logs',
                        help='Directorio para logs de TensorBoard')
    
    args = parser.parse_args()
    
    # Fijar seeds
    set_seeds(args.seed)
    
    print(f"\n{'='*60}")
    print("CONFIGURACIÓN DE ENTRENAMIENTO")
    print(f"{'='*60}")
    for arg, value in vars(args).items():
        print(f"{arg:20s}: {value}")
    print(f"{'='*60}\n")
    
    # Aquí iría la lógica de carga de datos y entrenamiento
    # Se completa en el notebook
    
    print("\n✅ Script de entrenamiento listo")
    print("   Usa este script con tus datasets preparados")


if __name__ == "__main__":
    main()
