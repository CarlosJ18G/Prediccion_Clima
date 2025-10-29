"""
Módulo para carga, limpieza y gestión de datos meteorológicos.
Fuentes: Meteostat (primaria) y OpenWeather (fallback).
"""

import os
import hashlib
import json
from datetime import datetime, timedelta
from typing import Optional, Tuple, Dict

import pandas as pd
import numpy as np
from meteostat import Point, Hourly, Stations
import requests


class WeatherDataLoader:
    """Clase para cargar datos meteorológicos de Meteostat y OpenWeather."""
    
    # Coordenadas de Medellín, Colombia
    MEDELLIN_LAT = 6.2442
    MEDELLIN_LON = -75.5812
    
    def __init__(self, data_dir: str = "../data"):
        """
        Inicializa el cargador de datos.
        
        Args:
            data_dir: Directorio base para guardar datos
        """
        self.data_dir = data_dir
        self.raw_dir = os.path.join(data_dir, "raw")
        self.processed_dir = os.path.join(data_dir, "processed")
        
        # Crear directorios si no existen
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
    
    def get_meteostat_data(
        self, 
        start: str, 
        end: str,
        lat: float = MEDELLIN_LAT,
        lon: float = MEDELLIN_LON
    ) -> pd.DataFrame:
        """
        Descarga datos históricos de Meteostat.
        
        Args:
            start: Fecha inicial (formato 'YYYY-MM-DD')
            end: Fecha final (formato 'YYYY-MM-DD')
            lat: Latitud
            lon: Longitud
            
        Returns:
            DataFrame con datos horarios
        """
        print(f"🌐 Descargando datos de Meteostat para ({lat}, {lon})...")
        
        # Buscar estaciones cercanas
        stations = Stations()
        stations = stations.nearby(lat, lon)
        station = stations.fetch(1)
        
        if station.empty:
            raise ValueError("No se encontraron estaciones cercanas en Meteostat")
        
        print(f"📍 Estación encontrada: {station.index[0]}")
        print(f"   Nombre: {station.iloc[0]['name']}")
        print(f"   Distancia: {station.iloc[0]['distance']:.2f} km")
        
        # Crear punto para la ubicación
        location = Point(lat, lon)
        
        # Convertir fechas
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        
        # Obtener datos horarios
        data = Hourly(location, start_dt, end_dt)
        df = data.fetch()
        
        if df.empty:
            raise ValueError("No se obtuvieron datos de Meteostat")
        
        print(f"✅ Datos descargados: {len(df)} registros")
        print(f"   Rango: {df.index.min()} a {df.index.max()}")
        
        return df
    
    def get_openweather_data(
        self,
        api_key: str,
        lat: float = MEDELLIN_LAT,
        lon: float = MEDELLIN_LON,
        days_back: int = 5
    ) -> pd.DataFrame:
        """
        Obtiene datos actuales/recientes de OpenWeather (fallback).
        
        Args:
            api_key: API key de OpenWeather
            lat: Latitud
            lon: Longitud
            days_back: Días hacia atrás para datos históricos
            
        Returns:
            DataFrame con datos
        """
        print(f"🌐 Descargando datos de OpenWeather...")
        
        # Nota: La API One Call 3.0 requiere suscripción de pago
        # Para este ejemplo usamos la API actual (gratuita)
        url = "https://api.openweathermap.org/data/2.5/weather"
        
        params = {
            'lat': lat,
            'lon': lon,
            'appid': api_key,
            'units': 'metric'
        }
        
        response = requests.get(url, params=params)
        
        if response.status_code != 200:
            raise ValueError(f"Error en OpenWeather API: {response.status_code}")
        
        data = response.json()
        
        # Convertir a formato DataFrame
        df = pd.DataFrame([{
            'time': pd.to_datetime(data['dt'], unit='s'),
            'temp': data['main']['temp'],
            'humidity': data['main']['humidity'],
            'pressure': data['main']['pressure'],
            'wind_speed': data['wind']['speed'],
            'description': data['weather'][0]['description']
        }])
        
        df.set_index('time', inplace=True)
        
        print(f"✅ Datos actuales descargados")
        
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Limpia el DataFrame de datos meteorológicos.
        
        Args:
            df: DataFrame crudo
            
        Returns:
            DataFrame limpio
        """
        print("\n🧹 Limpiando datos...")
        
        df_clean = df.copy()
        
        # Reindexar para cubrir todos los timestamps
        full_index = pd.date_range(
            start=df_clean.index.min(),
            end=df_clean.index.max(),
            freq='H'
        )
        df_clean = df_clean.reindex(full_index)
        
        # Convertir a UTC si no lo está
        if df_clean.index.tz is None:
            df_clean.index = df_clean.index.tz_localize('UTC')
        else:
            df_clean.index = df_clean.index.tz_convert('UTC')
        
        # Renombrar columnas si vienen de Meteostat
        column_mapping = {
            'temp': 'temperature',
            'rhum': 'humidity',
            'prcp': 'precipitation',
            'wspd': 'wind_speed',
            'pres': 'pressure'
        }
        
        df_clean = df_clean.rename(columns=column_mapping)
        
        # Reportar valores faltantes
        missing = df_clean.isnull().sum()
        if missing.sum() > 0:
            print(f"\n⚠️  Valores faltantes detectados:")
            for col in missing[missing > 0].index:
                pct = (missing[col] / len(df_clean)) * 100
                print(f"   {col}: {missing[col]} ({pct:.2f}%)")
        
        print(f"✅ Datos limpios: {len(df_clean)} registros")
        
        return df_clean
    
    def save_raw_data(
        self, 
        df: pd.DataFrame, 
        filename: str = "medellin_weather_raw.parquet"
    ) -> str:
        """
        Guarda datos crudos con metadatos.
        
        Args:
            df: DataFrame a guardar
            filename: Nombre del archivo
            
        Returns:
            Path del archivo guardado
        """
        filepath = os.path.join(self.raw_dir, filename)
        
        # Guardar como parquet (más eficiente)
        df.to_parquet(filepath)
        
        # Guardar metadatos
        metadata = {
            'download_date': datetime.now().isoformat(),
            'num_records': len(df),
            'date_range': {
                'start': df.index.min().isoformat(),
                'end': df.index.max().isoformat()
            },
            'columns': list(df.columns),
            'file_hash': self._compute_hash(filepath)
        }
        
        metadata_path = filepath.replace('.parquet', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n💾 Datos guardados en: {filepath}")
        print(f"   Metadatos en: {metadata_path}")
        
        return filepath
    
    def save_processed_data(
        self,
        df: pd.DataFrame,
        filename: str = "medellin_weather_processed.parquet"
    ) -> str:
        """
        Guarda datos procesados.
        
        Args:
            df: DataFrame procesado
            filename: Nombre del archivo
            
        Returns:
            Path del archivo guardado
        """
        filepath = os.path.join(self.processed_dir, filename)
        df.to_parquet(filepath)
        
        print(f"💾 Datos procesados guardados en: {filepath}")
        
        return filepath
    
    def load_processed_data(
        self,
        filename: str = "medellin_weather_processed.parquet"
    ) -> pd.DataFrame:
        """
        Carga datos procesados.
        
        Args:
            filename: Nombre del archivo
            
        Returns:
            DataFrame procesado
        """
        filepath = os.path.join(self.processed_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No se encontró el archivo: {filepath}")
        
        df = pd.read_parquet(filepath)
        print(f"📂 Datos cargados desde: {filepath}")
        print(f"   Registros: {len(df)}")
        
        return df
    
    @staticmethod
    def _compute_hash(filepath: str) -> str:
        """Calcula hash MD5 del archivo."""
        hash_md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()


def get_data_summary(df: pd.DataFrame) -> Dict:
    """
    Genera resumen estadístico de los datos.
    
    Args:
        df: DataFrame con datos meteorológicos
        
    Returns:
        Diccionario con estadísticas
    """
    summary = {
        'num_records': len(df),
        'date_range': {
            'start': df.index.min(),
            'end': df.index.max(),
            'days': (df.index.max() - df.index.min()).days
        },
        'missing_values': df.isnull().sum().to_dict(),
        'statistics': df.describe().to_dict()
    }
    
    return summary


if __name__ == "__main__":
    # Ejemplo de uso
    loader = WeatherDataLoader()
    
    # Descargar últimos 2 años de datos
    end_date = datetime.now()
    start_date = end_date - timedelta(days=730)
    
    try:
        df = loader.get_meteostat_data(
            start=start_date.strftime('%Y-%m-%d'),
            end=end_date.strftime('%Y-%m-%d')
        )
        
        df_clean = loader.clean_data(df)
        loader.save_raw_data(df_clean)
        
        summary = get_data_summary(df_clean)
        print(f"\n📊 Resumen de datos:")
        print(f"   Total registros: {summary['num_records']}")
        print(f"   Rango: {summary['date_range']['days']} días")
        
    except Exception as e:
        print(f"❌ Error: {e}")
