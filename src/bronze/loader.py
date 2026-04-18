# src\bronze\loader.py
import polars as pl
from deltalake import DeltaTable, write_deltalake
from pathlib import Path
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BronzeLoader:
    def __init__(self, bronze_path: Path):
        self.bronze_path = bronze_path
        self.bronze_path.mkdir(parents=True, exist_ok=True)
        
    def load_csv_batch(self, csv_path: Path, year: int, quarter: int = None):
        """Загрузка CSV файла в Delta Lake"""
        logger.info(f"Загрузка: {csv_path}")
        
        # Читаем CSV
        df = pl.read_csv(csv_path, try_parse_dates=True)
        
        # Добавляем метаданные
        df = df.with_columns([
            pl.lit(year).alias("ingestion_year"),
            pl.lit(quarter if quarter else 0).alias("ingestion_quarter"),
            pl.lit(datetime.now()).alias("ingestion_timestamp")
        ])
        
        delta_path = str(self.bronze_path / "flights")
        
        # Конвертируем в pandas для Delta Lake
        df_pandas = df.to_pandas()
        
        # Проверяем существование таблицы (ИСПРАВЛЕНО)
        table_exists = False
        if Path(delta_path).exists():
            try:
                dt = DeltaTable(delta_path)
                table_exists = True
            except:
                table_exists = False
        
        if table_exists:
            # Добавляем к существующей таблице
            write_deltalake(delta_path, df_pandas, mode="append")
            logger.info(f"Данные добавлены (год {year})")
        else:
            # Создаём новую таблицу
            write_deltalake(delta_path, df_pandas, mode="overwrite")
            logger.info(f"Создана таблица (год {year})")
    
    def optimize(self):
        """Оптимизация таблицы"""
        delta_path = str(self.bronze_path / "flights")
        if Path(delta_path).exists():
            try:
                dt = DeltaTable(delta_path)
                # Пытаемся выполнить оптимизацию
                try:
                    dt.optimize.compact()
                    logger.info("Таблица оптимизирована (compaction)")
                except AttributeError:
                    logger.info("Оптимизация не поддерживается в этой версии")
                except Exception as e:
                    logger.warning(f"Ошибка оптимизации: {e}")
            except Exception as e:
                logger.warning(f"Не удалось открыть таблицу: {e}")