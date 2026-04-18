# src\silver\transformer.py
import polars as pl
from deltalake import write_deltalake
from pathlib import Path
import logging
import shutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SilverTransformer:
    def __init__(self, bronze_path: Path, silver_path: Path):
        self.bronze_path = bronze_path
        self.silver_path = silver_path
        self.silver_path.mkdir(parents=True, exist_ok=True)
    
    def process_data(self):
        """Очистка и трансформация данных"""
        delta_path = self.bronze_path / "flights"
        
        # Проверяем существование таблицы
        if not delta_path.exists():
            logger.error(f"Таблица не найдена: {delta_path}")
            return None
        
        # Ищем файлы parquet в папке Delta таблицы
        parquet_files = list(delta_path.glob("*.parquet"))
        if not parquet_files:
            logger.error(f"Parquet файлы не найдены в {delta_path}")
            return None
        
        try:
            # Читаем все parquet файлы
            dfs = []
            for parquet_file in parquet_files:
                df = pl.read_parquet(parquet_file)
                dfs.append(df)
            
            if not dfs:
                logger.error("Нет данных для чтения")
                return None
            
            # Объединяем все DataFrame
            combined_df = pl.concat(dfs)
            logger.info(f"Загружено {len(combined_df)} записей из бронзового слоя")
            
            # Применяем фильтры и трансформации
            filtered_df = combined_df.filter(
                (pl.col("Cancelled") == 0) & 
                (pl.col("ArrDelay").is_not_null())
            )
            
            # Создаём новые признаки
            transformed_df = filtered_df.with_columns([
                (pl.col("CRSDepTime") // 100).alias("dep_hour"),
                (pl.col("DayOfWeek").is_in([6, 7])).alias("is_weekend"),
                (pl.col("ArrDelay") > 15).alias("is_delayed"),
                (pl.col("Origin") + pl.lit("-") + pl.col("Dest")).alias("route")
            ])
            
            # Выбираем нужные колонки
            result = transformed_df.select([
                "Year", "Month", "DayofMonth", "DayOfWeek",
                "FlightDate", "Marketing_Airline_Network",
                "Origin", "Dest", "route", "dep_hour", "is_weekend",
                "DepDelay", "ArrDelay", "is_delayed", "Distance"
            ])
            
            if len(result) > 0:
                silver_path = self.silver_path / "flights_silver"
                
                # Удаляем старую таблицу, если есть
                if silver_path.exists():
                    shutil.rmtree(silver_path)
                
                # Создаём новую таблицу
                write_deltalake(str(silver_path), result.to_pandas(), mode="overwrite")
                logger.info(f"Создана серебряная таблица с {len(result)} записями")
                return result
            else:
                logger.warning("Нет данных после фильтрации")
                return None
                
        except Exception as e:
            logger.error(f"Ошибка обработки: {e}", exc_info=True)
            return None