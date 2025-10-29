"""
Script rápido para entrenar un modelo LSTM básico
Esto permitirá que la API funcione mientras desarrollas modelos más complejos
"""

import sys
import os
import numpy as np
import pandas as pd
from datetime import datetime

# Añadir src al path
sys.path.append('src')

from features import FeatureEngineer
from windows import WindowGenerator
from model import ModelFactory
from train import set_seeds, get_callbacks, save_model_and_artifacts

# Configuración
LOOKBACK = 72  # 3 días
HORIZON = 24   # Predecir próximas 24 horas
BATCH_SIZE = 32
EPOCHS = 30
PATIENCE = 10

def main():
    print("=" * 80)
    print("🚀 ENTRENAMIENTO RÁPIDO DE MODELO LSTM")
    print("=" * 80)
    
    # 1. Cargar datos limpios
    print("\n📂 Cargando datos procesados...")
    data_path = 'data/processed/medellin_weather_clean.parquet'
    df = pd.read_parquet(data_path)
    print(f"✅ Datos cargados: {len(df):,} registros")
    print(f"   Variables: {df.columns.tolist()}")
    
    # 2. Seleccionar variables principales
    target = 'temperature'
    features = ['temperature', 'humidity', 'pressure', 'wind_speed']
    
    # Filtrar solo las que existan
    features = [f for f in features if f in df.columns]
    
    if target not in features:
        print(f"❌ Error: Variable objetivo '{target}' no encontrada")
        return
    
    df = df[features].copy()
    print(f"\n📊 Variables seleccionadas: {features}")
    
    # 3. Feature Engineering
    print("\n🔧 Aplicando feature engineering...")
    engineer = FeatureEngineer(scaler_type='standard')
    
    # Añadir features temporales
    df = engineer.add_time_features(df)
    
    # Añadir lags
    df = engineer.add_lag_features(df, columns=[target], lags=[1, 6, 12, 24])
    
    # Añadir rolling stats
    df = engineer.add_rolling_features(df, columns=[target], windows=[6, 12, 24])
    
    # Eliminar filas con NaN
    df = df.dropna()
    print(f"✅ Features creados. Registros finales: {len(df):,}")
    print(f"   Total features: {len(df.columns)}")
    
    # 4. Escalar datos
    print("\n📏 Escalando datos...")
    engineer.fit_scaler(df)
    df_scaled = engineer.transform(df)
    
    # Guardar scaler
    os.makedirs('models', exist_ok=True)
    scaler_path = 'models/scaler.pkl'
    engineer.save_scaler(scaler_path)
    print(f"✅ Scaler guardado en: {scaler_path}")
    
    # 5. Crear ventanas
    print(f"\n🪟 Creando ventanas (lookback={LOOKBACK}, horizon={HORIZON})...")
    window_gen = WindowGenerator(
        lookback=LOOKBACK,
        horizon=HORIZON,
        stride=1,
        batch_size=BATCH_SIZE
    )
    
    # Split temporal
    train_df, val_df, test_df = window_gen.split_train_val_test(
        df_scaled, 
        train_ratio=0.7, 
        val_ratio=0.15
    )
    
    print(f"   Train: {len(train_df)} registros")
    print(f"   Val:   {len(val_df)} registros")
    print(f"   Test:  {len(test_df)} registros")
    
    # Crear ventanas con NumPy (más simple y confiable)
    # Extraer solo la columna target para las labels
    target_idx = df_scaled.columns.get_loc(target)
    
    X_train, y_train = window_gen.create_windows_numpy(
        train_df.values, 
        labels=train_df.values[:, target_idx:target_idx+1]  # Solo columna temperatura
    )
    X_val, y_val = window_gen.create_windows_numpy(
        val_df.values,
        labels=val_df.values[:, target_idx:target_idx+1]
    )
    
    print(f"\n✅ Ventanas NumPy creadas:")
    print(f"   Train: X={X_train.shape}, y={y_train.shape}")
    print(f"   Val:   X={X_val.shape}, y={y_val.shape}")
    
    # 6. Crear modelo
    print("\n🧠 Creando modelo LSTM simple...")
    set_seeds(42)
    
    input_shape = (LOOKBACK, len(df_scaled.columns))
    factory = ModelFactory()
    model = factory.create_lstm_simple(
        input_shape=input_shape,
        output_steps=HORIZON,
        output_features=1,  # Solo predecimos temperatura
        units=64,
        dropout=0.2,
        learning_rate=1e-3
    )
    
    model.summary()
    
    # 7. Entrenar
    print("\n🏋️ Entrenando modelo...")
    print(f"   Épocas: {EPOCHS}")
    print(f"   Patience: {PATIENCE}")
    
    callbacks = get_callbacks(
        model_name='lstm_simple',
        patience=PATIENCE,
        checkpoint_dir='models',
        tensorboard_dir='logs'
    )
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    
    # 8. Guardar modelo
    print("\n💾 Guardando modelo...")
    save_model_and_artifacts(
        model=model,
        model_name='lstm_simple_quick',
        history=history,
        save_dir='models'
    )
    
    # También guardar en ruta fija para la API
    final_model_path = 'models/best_model'
    model.save(final_model_path)
    print(f"✅ Modelo también guardado en: {final_model_path} (para API)")
    print("\n" + "=" * 80)
    print("🎉 ENTRENAMIENTO COMPLETADO")
    print("=" * 80)
    print("\n📝 Próximos pasos:")
    print("   1. Reinicia la API (CTRL+C y vuelve a ejecutar)")
    print("   2. Prueba el endpoint: http://127.0.0.1:8000/model/info")
    print("   3. Realiza predicciones: http://127.0.0.1:8000/docs")
    print("\n💡 Tip: Usa los notebooks para entrenar modelos más avanzados")

if __name__ == '__main__':
    main()
