# Lakehouse-Polars-Delta-Lake-
Построение пайплайна обработки данных Bronze → Silver → Gold для анализа и прогнозирования задержек авиарейсов с использованием Polars и Delta Lake.
##  Цель работы
Построить полноценный пайплайн обработки данных (Bronze → Silver → Gold) для анализа и прогнозирования задержек авиарейсов с использованием современных технологий Data Lakehouse: **Polars** (Lazy API) и **Delta Lake**.

##  Используемые технологии

| Технология | Версия | Назначение |
|------------|--------|------------|
| **Python** | 3.14 | Основной язык |
| **Polars** | 0.20+ | Lazy обработка данных, pushdown оптимизация |
| **Delta Lake** | 0.15+ | Хранение данных, версионирование, ACID |
| **Matplotlib/Seaborn** | 3.7+ / 0.13+ | Визуализация |
| **MLflow** | 2.8+ | Отслеживание экспериментов |
| **NumPy/Pandas** | 1.24+ / 2.0+ | Дополнительные вычисления |

### 1.Создание виртуального окружения
```bash
python -m venv venv
venv\Scripts\activate
```
### 2.Установка зависимостей
```bash
pip install -r requirements.txt
```
### 3.Запуск основного пайплайна
```bash
python src/main_flight.py
```
<img width="867" height="558" alt="image" src="https://github.com/user-attachments/assets/94510480-bd23-4738-9bd8-fd77380d3455" />
### 4.Создание графиков
```bash
python src/create_all_plots.py
```
### 4.Результаты выполнения
Основная статистика
| Показатель | Значение |
|------------|----------|
| Всего рейсов в исходных данных | 582,425 |
| После очистки (Silver слой) | 554,621 |
| Потеря данных при очистке | ~4.8% |
| Средняя задержка | 6.8 минут |
| Медианная задержка | -5.0 минут |
| Процент задержек (>15 мин) | 22.8% |
| Минимальная задержка | -60 минут |
| Максимальная задержка | 300 минут |

###  Демонстрация Pushdown оптимизации
```python
query = (pl.scan_delta(str(silver_path))
    .filter(pl.col("Year") == 2023)           # Selection pushdown
    .filter(pl.col("is_delayed") == True)     # Selection pushdown
    .select(["Origin", "Dest", "ArrDelay"])   # Projection pushdown
    .group_by("Origin")
    .agg([
        pl.mean("ArrDelay").alias("avg_delay"),
        pl.len().alias("num_delays")
    ])
)

print(query.explain(optimized=True))
```
### Оптимизированный план запроса
```text
SORT BY [descending: [true]] [col("avg_delay")]
  AGGREGATE
    [col("ArrDelay").mean(), len()] BY [col("Origin")]
    FROM
    simple π 2/2 ["Origin", "ArrDelay"]
      Parquet SCAN []
      PROJECT 4/24 COLUMNS          ←  Проекция при чтении
      SELECTION: [([(col("is_delayed")) == (true)]) & ([(col("Year")) == (2023)])]  ←  Фильтры при чтении
```
###  Графики

| № | Название | Что показывает |
|---|----------|----------------|
| 1 | Распределение задержек | Асимметричное распределение |
| 2 | Задержки по дням недели | Выходные - меньше задержек |
| 3 | Задержки по часам | Пик в 7-9 и 16-19 часов |
| 4 | Boxplot по часам | Разброс задержек |
| 5 | Тепловая карта | День × час |
| 6 | Категории задержек | Малые и средние задержки |
| 7 | Зависимость от расстояния | Длинные маршруты - хуже |

<img width="1314" height="642" alt="image" src="https://github.com/user-attachments/assets/981932c0-a8e1-4dd0-949c-179be2aa8eb3" />
<img width="1410" height="646" alt="image" src="https://github.com/user-attachments/assets/5194a522-31bc-4331-9a24-c04da56ab2fa" />
<img width="1419" height="527" alt="image" src="https://github.com/user-attachments/assets/d44515b8-99aa-4e4a-a55e-3cdeb651ec98" />
<img width="1096" height="651" alt="image" src="https://github.com/user-attachments/assets/24436e6b-4ac7-43b0-bdd1-ff3c2ed373f1" />
<img width="1419" height="520" alt="image" src="https://github.com/user-attachments/assets/b3ed1251-5e9c-41ec-ab0c-42df36b9172c" />
<img width="1370" height="641" alt="image" src="https://github.com/user-attachments/assets/2e72f6b3-ed86-472a-94b1-07d39b9ea513" />
<img width="1422" height="628" alt="image" src="https://github.com/user-attachments/assets/9ef4ee44-c031-4c15-92f0-6a5f60927a38" />




