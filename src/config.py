# src\config.py
from pathlib import Path

# Базовые пути
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
RAW_DIR = DATA_DIR / "raw"
LOGS_DIR = BASE_DIR / "logs"

# Создаём папки
for dir_path in [BRONZE_DIR, SILVER_DIR, GOLD_DIR, RAW_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Настройки MLflow (локальная база данных)
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "flight_delay_prediction"

# Порог задержки для классификации (минут)
DELAY_THRESHOLD = 15

print("Конфигурация загружена")