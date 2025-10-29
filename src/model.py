"""
Módulo para definir arquitecturas de modelos LSTM y variantes.
Implementa factory pattern para crear diferentes modelos.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple, Optional, Dict


class ModelFactory:
    """Factory para crear diferentes arquitecturas de modelos."""
    
    @staticmethod
    def create_lstm_simple(
        input_shape: Tuple[int, int],
        output_steps: int,
        output_features: int = 1,
        units: int = 64,
        dropout: float = 0.2,
        learning_rate: float = 1e-3
    ) -> keras.Model:
        """
        Crea un modelo LSTM simple.
        
        Args:
            input_shape: (lookback, n_features)
            output_steps: Horizonte de predicción
            output_features: Número de variables a predecir
            units: Unidades LSTM
            dropout: Tasa de dropout
            learning_rate: Tasa de aprendizaje
            
        Returns:
            Modelo Keras compilado
        """
        inputs = layers.Input(shape=input_shape, name='input_sequence')
        
        # LSTM layer
        x = layers.LSTM(
            units,
            dropout=dropout,
            return_sequences=False,  # Solo último estado
            name='lstm_layer'
        )(inputs)
        
        # Capa densa para mapear a horizonte de salida
        x = layers.Dense(
            output_steps * output_features,
            activation='linear',
            name='output_projection'
        )(x)
        
        # Reshape a (horizon, features)
        outputs = layers.Reshape(
            (output_steps, output_features),
            name='output_reshape'
        )(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='LSTM_Simple')
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    @staticmethod
    def create_lstm_stacked(
        input_shape: Tuple[int, int],
        output_steps: int,
        output_features: int = 1,
        units: list = [64, 32],
        dropout: float = 0.2,
        learning_rate: float = 1e-3
    ) -> keras.Model:
        """
        Crea un modelo LSTM apilado (múltiples capas).
        
        Args:
            input_shape: (lookback, n_features)
            output_steps: Horizonte de predicción
            output_features: Número de variables a predecir
            units: Lista con unidades por cada capa LSTM
            dropout: Tasa de dropout
            learning_rate: Tasa de aprendizaje
            
        Returns:
            Modelo Keras compilado
        """
        inputs = layers.Input(shape=input_shape, name='input_sequence')
        
        x = inputs
        
        # Apilar capas LSTM
        for i, unit in enumerate(units):
            return_sequences = (i < len(units) - 1)  # Última capa no devuelve secuencias
            
            x = layers.LSTM(
                unit,
                dropout=dropout,
                return_sequences=return_sequences,
                name=f'lstm_layer_{i+1}'
            )(x)
        
        # Projection a salida
        x = layers.Dense(
            output_steps * output_features,
            activation='linear',
            name='output_projection'
        )(x)
        
        outputs = layers.Reshape(
            (output_steps, output_features),
            name='output_reshape'
        )(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='LSTM_Stacked')
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    @staticmethod
    def create_bidirectional_lstm(
        input_shape: Tuple[int, int],
        output_steps: int,
        output_features: int = 1,
        units: int = 64,
        dropout: float = 0.2,
        learning_rate: float = 1e-3
    ) -> keras.Model:
        """
        Crea un modelo LSTM bidireccional.
        
        Args:
            input_shape: (lookback, n_features)
            output_steps: Horizonte de predicción
            output_features: Número de variables a predecir
            units: Unidades LSTM
            dropout: Tasa de dropout
            learning_rate: Tasa de aprendizaje
            
        Returns:
            Modelo Keras compilado
        """
        inputs = layers.Input(shape=input_shape, name='input_sequence')
        
        # Bidirectional LSTM
        x = layers.Bidirectional(
            layers.LSTM(
                units,
                dropout=dropout,
                return_sequences=False
            ),
            name='bidirectional_lstm'
        )(inputs)
        
        x = layers.Dense(
            output_steps * output_features,
            activation='linear',
            name='output_projection'
        )(x)
        
        outputs = layers.Reshape(
            (output_steps, output_features),
            name='output_reshape'
        )(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='LSTM_Bidirectional')
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    @staticmethod
    def create_gru(
        input_shape: Tuple[int, int],
        output_steps: int,
        output_features: int = 1,
        units: int = 64,
        dropout: float = 0.2,
        learning_rate: float = 1e-3
    ) -> keras.Model:
        """
        Crea un modelo GRU (alternativa a LSTM, más eficiente).
        
        Args:
            input_shape: (lookback, n_features)
            output_steps: Horizonte de predicción
            output_features: Número de variables a predecir
            units: Unidades GRU
            dropout: Tasa de dropout
            learning_rate: Tasa de aprendizaje
            
        Returns:
            Modelo Keras compilado
        """
        inputs = layers.Input(shape=input_shape, name='input_sequence')
        
        # GRU layer
        x = layers.GRU(
            units,
            dropout=dropout,
            return_sequences=False,
            name='gru_layer'
        )(inputs)
        
        x = layers.Dense(
            output_steps * output_features,
            activation='linear',
            name='output_projection'
        )(x)
        
        outputs = layers.Reshape(
            (output_steps, output_features),
            name='output_reshape'
        )(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='GRU')
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    @staticmethod
    def create_cnn_lstm(
        input_shape: Tuple[int, int],
        output_steps: int,
        output_features: int = 1,
        cnn_filters: int = 64,
        lstm_units: int = 64,
        dropout: float = 0.2,
        learning_rate: float = 1e-3
    ) -> keras.Model:
        """
        Crea un modelo CNN-LSTM (CNN para patrones locales + LSTM).
        
        Args:
            input_shape: (lookback, n_features)
            output_steps: Horizonte de predicción
            output_features: Número de variables a predecir
            cnn_filters: Filtros de la capa Conv1D
            lstm_units: Unidades LSTM
            dropout: Tasa de dropout
            learning_rate: Tasa de aprendizaje
            
        Returns:
            Modelo Keras compilado
        """
        inputs = layers.Input(shape=input_shape, name='input_sequence')
        
        # CNN para capturar patrones locales
        x = layers.Conv1D(
            filters=cnn_filters,
            kernel_size=3,
            activation='relu',
            padding='same',
            name='conv1d_1'
        )(inputs)
        
        x = layers.MaxPooling1D(pool_size=2, name='maxpool_1')(x)
        
        x = layers.Conv1D(
            filters=cnn_filters // 2,
            kernel_size=3,
            activation='relu',
            padding='same',
            name='conv1d_2'
        )(x)
        
        # LSTM para capturar dependencias temporales
        x = layers.LSTM(
            lstm_units,
            dropout=dropout,
            return_sequences=False,
            name='lstm_layer'
        )(x)
        
        x = layers.Dense(
            output_steps * output_features,
            activation='linear',
            name='output_projection'
        )(x)
        
        outputs = layers.Reshape(
            (output_steps, output_features),
            name='output_reshape'
        )(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='CNN_LSTM')
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    @staticmethod
    def create_lstm_attention(
        input_shape: Tuple[int, int],
        output_steps: int,
        output_features: int = 1,
        units: int = 64,
        dropout: float = 0.2,
        learning_rate: float = 1e-3
    ) -> keras.Model:
        """
        Crea un modelo LSTM con mecanismo de atención.
        
        Args:
            input_shape: (lookback, n_features)
            output_steps: Horizonte de predicción
            output_features: Número de variables a predecir
            units: Unidades LSTM
            dropout: Tasa de dropout
            learning_rate: Tasa de aprendizaje
            
        Returns:
            Modelo Keras compilado
        """
        inputs = layers.Input(shape=input_shape, name='input_sequence')
        
        # LSTM que devuelve secuencias completas
        lstm_out = layers.LSTM(
            units,
            dropout=dropout,
            return_sequences=True,
            name='lstm_layer'
        )(inputs)
        
        # Capa de atención
        attention = layers.Attention(name='attention_layer')([lstm_out, lstm_out])
        
        # Concatenar LSTM output con atención
        x = layers.Concatenate(name='concat')([lstm_out, attention])
        
        # Pooling global o última posición
        x = layers.GlobalAveragePooling1D(name='global_pool')(x)
        
        # Projection
        x = layers.Dense(
            units,
            activation='relu',
            name='dense_intermediate'
        )(x)
        
        x = layers.Dropout(dropout)(x)
        
        x = layers.Dense(
            output_steps * output_features,
            activation='linear',
            name='output_projection'
        )(x)
        
        outputs = layers.Reshape(
            (output_steps, output_features),
            name='output_reshape'
        )(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='LSTM_Attention')
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model


def get_model(
    model_type: str,
    input_shape: Tuple[int, int],
    output_steps: int,
    output_features: int = 1,
    **kwargs
) -> keras.Model:
    """
    Factory function para obtener un modelo por tipo.
    
    Args:
        model_type: Tipo de modelo ('lstm_simple', 'lstm_stacked', 'gru', etc.)
        input_shape: Forma de entrada
        output_steps: Pasos de salida
        output_features: Features de salida
        **kwargs: Argumentos adicionales específicos del modelo
        
    Returns:
        Modelo Keras compilado
    """
    factory = ModelFactory()
    
    model_map = {
        'lstm_simple': factory.create_lstm_simple,
        'lstm_stacked': factory.create_lstm_stacked,
        'bidirectional': factory.create_bidirectional_lstm,
        'gru': factory.create_gru,
        'cnn_lstm': factory.create_cnn_lstm,
        'lstm_attention': factory.create_lstm_attention
    }
    
    if model_type not in model_map:
        raise ValueError(
            f"Modelo '{model_type}' no reconocido. "
            f"Opciones: {list(model_map.keys())}"
        )
    
    model = model_map[model_type](
        input_shape=input_shape,
        output_steps=output_steps,
        output_features=output_features,
        **kwargs
    )
    
    print(f"\n🤖 Modelo '{model_type}' creado")
    print(f"   Input shape: {input_shape}")
    print(f"   Output: ({output_steps}, {output_features})")
    print(f"   Parámetros: {model.count_params():,}")
    
    return model


if __name__ == "__main__":
    # Ejemplo de uso
    print("Ejemplo de creación de modelos\n")
    
    # Parámetros de ejemplo
    lookback = 72
    n_features = 5
    horizon = 24
    n_targets = 3
    
    input_shape = (lookback, n_features)
    
    # Crear LSTM simple
    model_simple = get_model(
        'lstm_simple',
        input_shape=input_shape,
        output_steps=horizon,
        output_features=n_targets,
        units=64,
        dropout=0.2
    )
    
    model_simple.summary()
