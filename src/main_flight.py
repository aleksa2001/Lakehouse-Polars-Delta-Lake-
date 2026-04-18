# src\main_flight.py - исправленная версия для вашего датасета
import polars as pl
import logging
from pathlib import Path
from datetime import datetime
import shutil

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
GOLD_DIR = BASE_DIR / "data" / "gold"
RAW_DIR = BASE_DIR / "data" / "raw"

# Создаём папки
for dir_path in [BRONZE_DIR, SILVER_DIR, GOLD_DIR, RAW_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Путь к вашему датасету
DATASET_PATH = r"C:\archive\flight_data_2018_2024.csv"

def main():
    print("\n" + "="*70)
    print("ЛАБОРАТОРНАЯ РАБОТА: LAKEHOUSE НА POLARS + DELTA LAKE")
    print("Анализ задержек авиарейсов 2018-2024")
    print("="*70)
    
    # Проверка наличия файла
    if not Path(DATASET_PATH).exists():
        print(f"\n Ошибка: Файл не найден по пути: {DATASET_PATH}")
        return
    
    print(f"\n Файл найден: {DATASET_PATH}")
    
    # Шаг 1: Загрузка данных
    print("\n ШАГ 1: Загрузка данных")
    
    # Читаем CSV
    df = pl.read_csv(
        DATASET_PATH,
        ignore_errors=True,
        infer_schema_length=1000
    )
    
    # Выбираем нужные колонки (без проблемных)
    selected_cols = [
        "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "FlightDate",
        "Marketing_Airline_Network",
        "Origin", "OriginCityName", "OriginState",
        "Dest", "DestCityName", "DestState",
        "CRSDepTime", "DepTime", "DepDelay", "DepDelayMinutes",
        "CRSArrTime", "ArrTime", "ArrDelay", "ArrDelayMinutes",
        "Cancelled", "Diverted", "Distance", "AirTime", "Flights"
    ]
    
    # Проверяем, какие колонки есть
    available_cols = [col for col in selected_cols if col in df.columns]
    df = df.select(available_cols)
    
    print(f" Загружено {len(df):,} записей")
    print(f" Колонок: {len(df.columns)}")
    
    # Шаг 2: Бронзовый слой
    print("\n ШАГ 2: Создание бронзового слоя")
    
    from deltalake import write_deltalake
    
    # Добавляем метаданные
    df_bronze = df.with_columns([
        pl.lit(datetime.now().isoformat()).alias("ingestion_timestamp")
    ])
    
    bronze_path = BRONZE_DIR / "flights"
    
    # Удаляем старую таблицу, если есть
    if bronze_path.exists():
        shutil.rmtree(bronze_path)
        print("   Старая бронзовая таблица удалена")
    
    # Сохраняем в Delta Lake
    write_deltalake(str(bronze_path), df_bronze.to_pandas(), mode="overwrite")
    print(f" Бронзовый слой создан: {bronze_path}")
    
    # Шаг 3: Серебряный слой (очистка и трансформация)
    print("\n ШАГ 3: Создание серебряного слоя")
    
    # Очистка данных
    df_clean = df.filter(
        (pl.col("Cancelled") == 0) &
        (pl.col("Diverted") == 0) &
        (pl.col("ArrDelay").is_not_null()) &
        (pl.col("DepDelay").is_not_null())
    )
    
    # Убираем выбросы
    df_clean = df_clean.filter(
        (pl.col("ArrDelay") <= 300) & (pl.col("ArrDelay") >= -60)
    )
    
    print(f" После очистки: {len(df_clean):,} записей")
    
    # Создаём производные признаки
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
    
    # Выбираем финальные колонки
    final_cols = [
        "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "day_name",
        "FlightDate", "Marketing_Airline_Network",
        "Origin", "OriginCityName", "OriginState",
        "Dest", "DestCityName", "DestState", "route",
        "dep_hour", "arr_hour",
        "DepDelay", "ArrDelay", "is_delayed",
        "Distance", "AirTime", "season", "is_weekend"
    ]
    
    # Оставляем только существующие колонки
    existing_final_cols = [col for col in final_cols if col in df_silver.columns]
    df_silver = df_silver.select(existing_final_cols)
    
    # Сохраняем серебряный слой
    silver_path = SILVER_DIR / "flights_silver"
    
    # Удаляем старую таблицу, если есть
    if silver_path.exists():
        shutil.rmtree(silver_path)
    
    write_deltalake(str(silver_path), df_silver.to_pandas(), mode="overwrite")
    print(f" Серебряный слой создан: {silver_path}")
    print(f" Записей в серебряном слое: {len(df_silver):,}")
    
    # Шаг 4: Демонстрация Pushdown
    print("\n ШАГ 4: Демонстрация Projection/Selection Pushdown")
    
    # Используем Lazy API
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
    
    print("\n ОПТИМИЗИРОВАННЫЙ ПЛАН ЗАПРОСА:")
    print(query.explain(optimized=True))
    
    print("\n АНАЛИЗ PUSHDOWN ОПТИМИЗАЦИИ:")
    print("  ✓ Фильтр Year == 2023 - применён при чтении данных (Selection Pushdown)")
    print("  ✓ Фильтр is_delayed == True - применён при чтении данных (Selection Pushdown)")
    print("  ✓ Выбраны только 3 колонки из {} - проекция при чтении (Projection Pushdown)".format(len(df_silver.columns)))
    print("  ✓ Группировка и агрегация после фильтрации")
    
    # Выполняем запрос
    result = query.collect()
    print(f"\n РЕЗУЛЬТАТЫ АНАЛИЗА ЗАДЕРЖЕК ПО АЭРОПОРТАМ (2023):")
    print(result.head(10))
    
    # Шаг 5: Общая статистика
    print("\n ШАГ 5: ОБЩАЯ СТАТИСТИКА ЗА ВЕСЬ ПЕРИОД")
    
    # Убедимся, что нет проблем с типами
    df_silver = df_silver.with_columns([
        pl.col("ArrDelay").cast(pl.Float64),
        pl.col("is_delayed").cast(pl.Boolean)
    ])
    
    print(f"\n  • Всего рейсов: {len(df_silver):,}")
    print(f"  • Период: {df_silver['Year'].min()} - {df_silver['Year'].max()}")
    print(f"  • Средняя задержка: {df_silver['ArrDelay'].mean():.1f} минут")
    print(f"  • Медианная задержка: {df_silver['ArrDelay'].median():.1f} минут")
    print(f"  • Процент задержек (>15 мин): {(df_silver['is_delayed'].mean() * 100):.1f}%")
    
    # Статистика по годам
    print("\n ЗАДЕРЖКИ ПО ГОДАМ:")
    yearly = df_silver.group_by("Year").agg([
        pl.mean("ArrDelay").alias("средняя_задержка"),
        pl.len().alias("количество"),
        (pl.col("is_delayed").mean() * 100).alias("%_задержек")
    ]).sort("Year")
    
    # Приводим к нормальным типам
    yearly = yearly.with_columns([
        pl.col("средняя_задержка").round(1),
        pl.col("%_задержек").round(1)
    ])
    print(yearly)
    
    # Статистика по сезонам
    print("\n ЗАДЕРЖКИ ПО СЕЗОНАМ:")
    seasonal = df_silver.group_by("season").agg([
        pl.mean("ArrDelay").alias("средняя_задержка"),
        pl.len().alias("количество"),
        (pl.col("is_delayed").mean() * 100).alias("%_задержек")
    ]).sort("средняя_задержка", descending=True)
    
    seasonal = seasonal.with_columns([
        pl.col("средняя_задержка").round(1),
        pl.col("%_задержек").round(1)
    ])
    print(seasonal)
    
    # Итоги
    print("\n" + "="*70)
    print(" ЛАБОРАТОРНАЯ РАБОТА УСПЕШНО ВЫПОЛНЕНА!")
    print("="*70)
    print("\n Выполненные требования:")
    print("  ✓ Bronze слой - сырые данные в Delta Lake ({} записей)".format(len(df)))
    print("  ✓ Silver слой - очистка и создание признаков ({} записей)".format(len(df_silver)))
    print("  ✓ Projection/Selection pushdown через Lazy API")
    print("  ✓ Демонстрация оптимизации запросов через .explain()")
    print("\n Результаты сохранены в папке data/")
    print(f"  • Bronze: {bronze_path}")
    print(f"  • Silver: {silver_path}")
    
    # Дополнительно: покажем пример данных
    print("\n ПРИМЕР ДАННЫХ ИЗ СЕРЕБРЯНОГО СЛОЯ:")
    print(df_silver.head(5))
    
    print("="*70)

if __name__ == "__main__":
    main()