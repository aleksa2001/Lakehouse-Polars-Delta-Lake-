# src\main_flight_with_viz.py - Полная версия с визуализацией
import polars as pl
import logging
from pathlib import Path
from datetime import datetime
import shutil
import subprocess
import sys

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Пути
BASE_DIR = Path(__file__).parent.parent
BRONZE_DIR = BASE_DIR / "data" / "bronze"
SILVER_DIR = BASE_DIR / "data" / "silver"
PLOTS_DIR = BASE_DIR / "plots"

# Создаём папки
for dir_path in [BRONZE_DIR, SILVER_DIR, PLOTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Путь к вашему датасету
DATASET_PATH = r"C:\archive\flight_data_2018_2024.csv"

def main():
    print("\n" + "="*70)
    print("ЛАБОРАТОРНАЯ РАБОТА: LAKEHOUSE НА POLARS + DELTA LAKE")
    print("Анализ задержек авиарейсов 2018-2024 с визуализацией")
    print("="*70)
    
    # Проверка наличия файла
    if not Path(DATASET_PATH).exists():
        print(f"\n❌ Ошибка: Файл не найден по пути: {DATASET_PATH}")
        return
    
    print(f"\n✅ Файл найден: {DATASET_PATH}")
    
    # Шаг 1: Загрузка данных
    print("\n📁 ШАГ 1: Загрузка данных")
    
    df = pl.read_csv(
        DATASET_PATH,
        ignore_errors=True,
        infer_schema_length=1000
    )
    
    selected_cols = [
        "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "FlightDate",
        "Marketing_Airline_Network",
        "Origin", "OriginCityName", "OriginState",
        "Dest", "DestCityName", "DestState",
        "CRSDepTime", "DepTime", "DepDelay", "DepDelayMinutes",
        "CRSArrTime", "ArrTime", "ArrDelay", "ArrDelayMinutes",
        "Cancelled", "Diverted", "Distance", "AirTime", "Flights"
    ]
    
    available_cols = [col for col in selected_cols if col in df.columns]
    df = df.select(available_cols)
    
    print(f"✅ Загружено {len(df):,} записей")
    print(f"✅ Колонок: {len(df.columns)}")
    
    # Шаг 2: Бронзовый слой
    print("\n🥉 ШАГ 2: Создание бронзового слоя")
    
    from deltalake import write_deltalake
    
    df_bronze = df.with_columns([
        pl.lit(datetime.now().isoformat()).alias("ingestion_timestamp")
    ])
    
    bronze_path = BRONZE_DIR / "flights"
    
    if bronze_path.exists():
        shutil.rmtree(bronze_path)
    
    write_deltalake(str(bronze_path), df_bronze.to_pandas(), mode="overwrite")
    print(f"✅ Бронзовый слой создан: {bronze_path}")
    
    # Шаг 3: Серебряный слой
    print("\n🥈 ШАГ 3: Создание серебряного слоя")
    
    df_clean = df.filter(
        (pl.col("Cancelled") == 0) &
        (pl.col("Diverted") == 0) &
        (pl.col("ArrDelay").is_not_null()) &
        (pl.col("DepDelay").is_not_null()) &
        (pl.col("ArrDelay") <= 300) &
        (pl.col("ArrDelay") >= -60)
    )
    
    print(f"✅ После очистки: {len(df_clean):,} записей")
    
    df_silver = df_clean.with_columns([
        (pl.col("CRSDepTime") // 100).cast(pl.Int32).alias("dep_hour"),
        (pl.col("CRSArrTime") // 100).cast(pl.Int32).alias("arr_hour"),
        (pl.col("ArrDelay") > 15).alias("is_delayed"),
        (pl.col("Origin") + pl.lit("-") + pl.col("Dest")).alias("route"),
        pl.col("DayOfWeek").map_elements(
            lambda x: ["Пн","Вт","Ср","Чт","Пт","Сб","Вс"][x-1] if x and 1 <= x <= 7 else "?",
            return_dtype=pl.String
        ).alias("day_name"),
        pl.col("Month").map_elements(
            lambda x: "Зима" if x in [12,1,2] else "Весна" if x in [3,4,5] else "Лето" if x in [6,7,8] else "Осень",
            return_dtype=pl.String
        ).alias("season"),
        (pl.col("DayOfWeek").is_in([6,7])).alias("is_weekend")
    ])
    
    final_cols = [
        "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "day_name",
        "FlightDate", "Marketing_Airline_Network",
        "Origin", "OriginCityName", "OriginState",
        "Dest", "DestCityName", "DestState", "route",
        "dep_hour", "arr_hour",
        "DepDelay", "ArrDelay", "is_delayed",
        "Distance", "AirTime", "season", "is_weekend"
    ]
    
    existing_final_cols = [col for col in final_cols if col in df_silver.columns]
    df_silver = df_silver.select(existing_final_cols)
    
    silver_path = SILVER_DIR / "flights_silver"
    
    if silver_path.exists():
        shutil.rmtree(silver_path)
    
    write_deltalake(str(silver_path), df_silver.to_pandas(), mode="overwrite")
    print(f"✅ Серебряный слой создан: {silver_path}")
    print(f"✅ Записей в серебряном слое: {len(df_silver):,}")
    
    # Шаг 4: Демонстрация Pushdown
    print("\n🚀 ШАГ 4: Демонстрация Projection/Selection Pushdown")
    
    query = (pl.scan_delta(str(silver_path))
        .filter(pl.col("Year") == 2023)
        .filter(pl.col("is_delayed") == True)
        .select(["Origin", "Dest", "ArrDelay"])
        .group_by("Origin")
        .agg([
            pl.mean("ArrDelay").alias("avg_delay"),
            pl.len().alias("num_delays")
        ])
        .sort("avg_delay", descending=True)
    )
    
    print("\n📊 ОПТИМИЗИРОВАННЫЙ ПЛАН ЗАПРОСА:")
    print(query.explain(optimized=True))
    
    print("\n🔍 АНАЛИЗ PUSHDOWN ОПТИМИЗАЦИИ:")
    print("  ✓ Фильтр Year == 2023 - применён при чтении данных")
    print("  ✓ Фильтр is_delayed == True - применён при чтении данных")
    print(f"  ✓ Выбраны только 3 колонки из {len(df_silver.columns)} - проекция при чтении")
    
    # Шаг 5: Статистика
    print("\n📊 ШАГ 5: ОБЩАЯ СТАТИСТИКА")
    
    df_silver = df_silver.with_columns([
        pl.col("ArrDelay").cast(pl.Float64),
        pl.col("is_delayed").cast(pl.Boolean)
    ])
    
    print(f"\n  • Всего рейсов: {len(df_silver):,}")
    print(f"  • Период: {df_silver['Year'].min()} - {df_silver['Year'].max()}")
    print(f"  • Средняя задержка: {df_silver['ArrDelay'].mean():.1f} минут")
    print(f"  • Медианная задержка: {df_silver['ArrDelay'].median():.1f} минут")
    print(f"  • Процент задержек (>15 мин): {(df_silver['is_delayed'].mean() * 100):.1f}%")
    
    # Шаг 6: Визуализация
    print("\n📈 ШАГ 6: СОЗДАНИЕ ГРАФИКОВ")
    
    # Импортируем и запускаем визуализацию
    from visualization import create_visualizations
    plots_dir = create_visualizations()
    
    # Итоги
    print("\n" + "="*70)
    print("✅ ЛАБОРАТОРНАЯ РАБОТА УСПЕШНО ВЫПОЛНЕНА!")
    print("="*70)
    print("\n✅ Выполненные требования:")
    print("  ✓ Bronze слой - сырые данные в Delta Lake")
    print("  ✓ Silver слой - очистка и создание признаков")
    print("  ✓ Projection/Selection pushdown через Lazy API")
    print("  ✓ Визуализация результатов (7 графиков)")
    print("\n📁 Результаты:")
    print(f"  • Bronze: {bronze_path}")
    print(f"  • Silver: {silver_path}")
    print(f"  • Графики: {plots_dir}")
    print("="*70)

if __name__ == "__main__":
    main()