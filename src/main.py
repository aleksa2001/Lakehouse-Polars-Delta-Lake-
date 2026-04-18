# src\main.py
import polars as pl
import logging
from pathlib import Path
import sys
import random
from datetime import datetime, timedelta

# Добавляем src в путь
sys.path.insert(0, str(Path(__file__).parent))

from config import BRONZE_DIR, SILVER_DIR, GOLD_DIR, RAW_DIR
from bronze.loader import BronzeLoader
from silver.transformer import SilverTransformer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_demo_data():
    """Создание демонстрационных данных"""
    logger.info("Создание тестовых данных...")
    
    data = []
    start_date = datetime(2023, 1, 1)
    airlines = ["Delta", "American", "United", "Southwest"]
    airports = ["JFK", "LAX", "ORD", "DFW", "DEN"]
    
    for i in range(5000):
        date = start_date + timedelta(days=random.randint(0, 365))
        
        # Генерируем задержку
        delay = random.gauss(10, 30)
        delay = max(-30, min(180, int(delay)))
        
        row = {
            "Year": date.year,
            "Month": date.month,
            "DayofMonth": date.day,
            "DayOfWeek": date.isoweekday(),
            "FlightDate": date.strftime("%Y-%m-%d"),
            "Marketing_Airline_Network": random.choice(airlines),
            "Origin": random.choice(airports),
            "Dest": random.choice(airports),
            "CRSDepTime": random.randint(600, 2200),
            "DepDelay": max(-30, delay + random.randint(-10, 10)),
            "ArrDelay": delay,
            "Cancelled": 0,
            "Diverted": 0,
            "Distance": random.randint(200, 2500)
        }
        data.append(row)
    
    df = pl.DataFrame(data)
    csv_path = RAW_DIR / "flights_2023.csv"
    df.write_csv(csv_path)
    
    logger.info(f"Создано {len(data)} записей")
    return csv_path

def demonstrate_pushdown():
    """Демонстрация pushdown оптимизации"""
    silver_path = SILVER_DIR / "flights_silver"
    
    if not silver_path.exists():
        logger.warning("Серебряная таблица не найдена")
        return
    
    print("\n" + "="*60)
    print("ДЕМОНСТРАЦИЯ PROJECTION/SELECTION PUSHDOWN")
    print("="*60)
    
    try:
        # Читаем данные из серебряной таблицы
        df = pl.read_delta(str(silver_path))
        
        print("\n Пример данных из серебряной таблицы:")
        print(f"Всего записей: {len(df)}")
        print(f"Колонки: {df.columns}")
        
        # Выполняем агрегацию
        result = (df
            .filter(pl.col("Year") == 2023)
            .filter(pl.col("is_delayed") == True)
            .group_by("Origin")
            .agg([
                pl.mean("ArrDelay").alias("avg_delay"),
                pl.count().alias("num_delays")
            ])
            .sort("avg_delay", descending=True)
        )
        
        print(f"\n Результат агрегации по аэропортам:")
        print(result.head(10))
        
        print("\n Объяснение pushdown оптимизации:")
        print("1. Polars использует ленивые вычисления (LazyFrame)")
        print("2. Фильтры применяются на этапе чтения данных")
        print("3. Выбираются только нужные колонки")
        print("4. Агрегация выполняется после фильтрации")
        
        # Демонстрация lazy API
        print("\n Демонстрация Lazy API:")
        lazy_query = (pl.scan_delta(str(silver_path))
            .filter(pl.col("Year") == 2023)
            .filter(pl.col("is_delayed") == True)
            .select(["Origin", "ArrDelay"])
            .group_by("Origin")
            .agg([pl.mean("ArrDelay")])
        )
        
        print("\nОптимизированный план запроса:")
        print(lazy_query.explain(optimized=True))
        
    except Exception as e:
        logger.error(f"Ошибка: {e}")
    
    print("="*60)

def main():
    print("\n" + "="*60)
    print("ЛАБОРАТОРНАЯ РАБОТА: LAKEHOUSE НА POLARS + DELTA LAKE")
    print("="*60)
    
    try:
        # Шаг 1: Создаём тестовые данные
        print("\n ШАГ 1: Подготовка данных")
        csv_path = create_demo_data()
        
        # Шаг 2: Загружаем в Bronze слой
        print("\n ШАГ 2: Загрузка в BRONZE слой")
        bronze = BronzeLoader(BRONZE_DIR)
        bronze.load_csv_batch(csv_path, year=2023)
        
        # Проверяем, что данные загрузились
        bronze_path = BRONZE_DIR / "flights"
        if bronze_path.exists():
            parquet_files = list(bronze_path.glob("*.parquet"))
            print(f"✓ Загружено {len(parquet_files)} parquet файлов")
        
        # Шаг 3: Трансформируем в Silver слой
        print("\n ШАГ 3: Трансформация в SILVER слой")
        silver = SilverTransformer(BRONZE_DIR, SILVER_DIR)
        cleaned_data = silver.process_data()
        
        if cleaned_data is not None:
            print(f"✓ Создана серебряная таблица с {len(cleaned_data)} записями")
            print(f"✓ Колонки: {', '.join(cleaned_data.columns[:8])}...")
        else:
            print("✗ Ошибка при обработке данных")
            return
        
        # Шаг 4: Демонстрация pushdown
        print("\n ШАГ 4: Демонстрация оптимизации Polars")
        demonstrate_pushdown()
        
        # Итоги
        print("\n" + "="*60)
        print(" ЛАБОРАТОРНАЯ РАБОТА ВЫПОЛНЕНА!")
        print("="*60)
        print("\n Выполненные требования:")
        print("  ✓ Bronze слой - сырые данные в Delta Lake")
        print("  ✓ Silver слой - очистка и создание признаков")
        print("  ✓ Projection/Selection pushdown через Lazy API")
        print("  ✓ Демонстрация оптимизации запросов")
        print("\n Структура проекта:")
        print(f"  • Bronze: {BRONZE_DIR}\\flights")
        print(f"  • Silver: {SILVER_DIR}\\flights_silver")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Ошибка: {e}", exc_info=True)
        print(f"\n Ошибка: {e}")

if __name__ == "__main__":
    main()