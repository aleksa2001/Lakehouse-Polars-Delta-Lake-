# src\visualization.py - Визуализация данных о задержках рейсов
import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# Настройка русского шрифта
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# Пути
SILVER_DIR = Path(__file__).parent.parent / "data" / "silver"

def create_visualizations():
    """Создание всех графиков для анализа задержек"""
    
    print("\n" + "="*60)
    print("ВИЗУАЛИЗАЦИЯ ДАННЫХ О ЗАДЕРЖКАХ РЕЙСОВ")
    print("="*60)
    
    # Загружаем данные из серебряного слоя
    silver_path = SILVER_DIR / "flights_silver"
    
    if not silver_path.exists():
        print("❌ Серебряный слой не найден. Сначала запустите main_flight.py")
        return
    
    df = pl.read_delta(str(silver_path))
    print(f"✅ Загружено {len(df):,} записей")
    
    # Конвертируем в pandas для удобства визуализации
    df_pd = df.to_pandas()
    
    # Создаём папку для графиков
    plots_dir = Path(__file__).parent.parent / "plots"
    plots_dir.mkdir(exist_ok=True)
    
    # 1. Распределение задержек
    print("\n📊 1. Создание графика распределения задержек...")
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Ограничим диапазон для лучшей визуализации (-30 до 120 минут)
    delays = df_pd['ArrDelay'].clip(-30, 120)
    
    ax.hist(delays, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(x=0, color='green', linestyle='--', linewidth=2, label='Вовремя')
    ax.axvline(x=15, color='red', linestyle='--', linewidth=2, label='Порог задержки (15 мин)')
    ax.axvline(x=df_pd['ArrDelay'].mean(), color='orange', linestyle='-', linewidth=2, 
               label=f'Средняя: {df_pd["ArrDelay"].mean():.1f} мин')
    ax.axvline(x=df_pd['ArrDelay'].median(), color='purple', linestyle='-', linewidth=2,
               label=f'Медиана: {df_pd["ArrDelay"].median():.1f} мин')
    
    ax.set_xlabel('Задержка прибытия (минуты)', fontsize=12)
    ax.set_ylabel('Количество рейсов', fontsize=12)
    ax.set_title('Распределение задержек рейсов', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'distribution_delays.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ Сохранён: plots/distribution_delays.png")
    
    # 2. Задержки по дням недели
    print("\n📅 2. Создание графика задержек по дням недели...")
    day_names = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
    daily_stats = df.group_by('DayOfWeek').agg([
        pl.mean('ArrDelay').alias('mean_delay'),
        pl.median('ArrDelay').alias('median_delay'),
        (pl.col('is_delayed').mean() * 100).alias('delay_percentage')
    ]).sort('DayOfWeek').to_pandas()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Средняя задержка по дням
    ax1.bar(day_names, daily_stats['mean_delay'], color='coral', edgecolor='black')
    ax1.set_xlabel('День недели', fontsize=12)
    ax1.set_ylabel('Средняя задержка (минуты)', fontsize=12)
    ax1.set_title('Средняя задержка по дням недели', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Процент задержек по дням
    ax2.bar(day_names, daily_stats['delay_percentage'], color='lightgreen', edgecolor='black')
    ax2.set_xlabel('День недели', fontsize=12)
    ax2.set_ylabel('Процент задержек (>15 мин)', fontsize=12)
    ax2.set_title('Доля задержек по дням недели', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'delays_by_weekday.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ Сохранён: plots/delays_by_weekday.png")
    
    # 3. Задержки по часам
    print("\n⏰ 3. Создание графика задержек по часам...")
    hourly_stats = df.group_by('dep_hour').agg([
        pl.mean('ArrDelay').alias('mean_delay'),
        pl.len().alias('count'),
        (pl.col('is_delayed').mean() * 100).alias('delay_percentage')
    ]).sort('dep_hour').to_pandas()
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Средняя задержка по часам
    ax1.plot(hourly_stats['dep_hour'], hourly_stats['mean_delay'], 
             marker='o', linewidth=2, markersize=6, color='steelblue')
    ax1.fill_between(hourly_stats['dep_hour'], hourly_stats['mean_delay'], alpha=0.3)
    ax1.axvline(x=7, color='red', linestyle='--', alpha=0.5, label='Утренний пик')
    ax1.axvline(x=9, color='red', linestyle='--', alpha=0.5)
    ax1.axvline(x=16, color='orange', linestyle='--', alpha=0.5, label='Вечерний пик')
    ax1.axvline(x=19, color='orange', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Час вылета', fontsize=12)
    ax1.set_ylabel('Средняя задержка (минуты)', fontsize=12)
    ax1.set_title('Зависимость задержки от времени вылета', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Процент задержек по часам
    ax2.bar(hourly_stats['dep_hour'], hourly_stats['delay_percentage'], 
            color='lightcoral', edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Час вылета', fontsize=12)
    ax2.set_ylabel('Процент задержек (%)', fontsize=12)
    ax2.set_title('Доля задержек по часам вылета', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'delays_by_hour.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ Сохранён: plots/delays_by_hour.png")
    
    # 4. Задержки по авиакомпаниям (топ-10)
    print("\n✈️ 4. Создание графика задержек по авиакомпаниям...")
    airline_stats = df.group_by('Marketing_Airline_Network').agg([
        pl.mean('ArrDelay').alias('mean_delay'),
        pl.len().alias('count'),
        (pl.col('is_delayed').mean() * 100).alias('delay_percentage')
    ]).filter(pl.col('count') > 1000).sort('mean_delay', descending=True).head(10).to_pandas()
    
    if len(airline_stats) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Средняя задержка
        ax1.barh(airline_stats['Marketing_Airline_Network'], airline_stats['mean_delay'], 
                 color='teal', edgecolor='black')
        ax1.set_xlabel('Средняя задержка (минуты)', fontsize=12)
        ax1.set_title('Топ-10 авиакомпаний по средней задержке', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='x')
        
        # Процент задержек
        ax2.barh(airline_stats['Marketing_Airline_Network'], airline_stats['delay_percentage'],
                 color='salmon', edgecolor='black')
        ax2.set_xlabel('Процент задержек (%)', fontsize=12)
        ax2.set_title('Топ-10 авиакомпаний по доле задержек', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'delays_by_airline.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("   ✅ Сохранён: plots/delays_by_airline.png")
    
    # 5. Boxplot задержек по часам
    print("\n📦 5. Создание boxplot задержек по часам...")
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Подготовка данных для boxplot
    boxplot_data = []
    hours = []
    for hour in range(6, 22):  # Часы с 6 до 21
        hour_data = df_pd[df_pd['dep_hour'] == hour]['ArrDelay'].clip(-30, 120)
        if len(hour_data) > 50:
            boxplot_data.append(hour_data)
            hours.append(hour)
    
    bp = ax.boxplot(boxplot_data, labels=hours, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.7)
    
    ax.axhline(y=0, color='green', linestyle='--', linewidth=1, label='Вовремя')
    ax.axhline(y=15, color='red', linestyle='--', linewidth=1, label='Порог задержки')
    ax.set_xlabel('Час вылета', fontsize=12)
    ax.set_ylabel('Задержка (минуты)', fontsize=12)
    ax.set_title('Распределение задержек по часам вылета (Boxplot)', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'boxplot_delays_by_hour.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ Сохранён: plots/boxplot_delays_by_hour.png")
    
    # 6. Тепловая карта (день недели × час)
    print("\n🔥 6. Создание тепловой карты задержек...")
    pivot_data = df.group_by(['DayOfWeek', 'dep_hour']).agg([
        pl.mean('ArrDelay').alias('mean_delay')
    ]).to_pandas()
    
    heatmap_data = pivot_data.pivot(index='DayOfWeek', columns='dep_hour', values='mean_delay')
    heatmap_data = heatmap_data.reindex(range(1, 8))
    heatmap_data = heatmap_data[[c for c in heatmap_data.columns if 6 <= c <= 21]]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(heatmap_data.values, cmap='RdYlGn_r', aspect='auto', interpolation='nearest')
    
    ax.set_xticks(range(len(heatmap_data.columns)))
    ax.set_xticklabels(heatmap_data.columns)
    ax.set_yticks(range(len(heatmap_data.index)))
    ax.set_yticklabels(['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс'])
    
    plt.colorbar(im, ax=ax, label='Средняя задержка (минуты)')
    ax.set_xlabel('Час вылета', fontsize=12)
    ax.set_ylabel('День недели', fontsize=12)
    ax.set_title('Тепловая карта задержек (день недели × час вылета)', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'heatmap_delays.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ Сохранён: plots/heatmap_delays.png")
    
    # 7. Pie chart - распределение категорий задержек
    print("\n🥧 7. Создание круговой диаграммы категорий задержек...")
    df_with_category = df.with_columns([
        pl.col("ArrDelay").map_elements(
            lambda x: "Вовремя" if x <= 0 else
                     "Малая (1-15)" if x <= 15 else
                     "Средняя (16-60)" if x <= 60 else "Большая (>60)",
            return_dtype=pl.String
        ).alias("delay_category")
    ])
    
    category_stats = df_with_category.group_by("delay_category").agg([
        pl.len().alias("count")
    ]).to_pandas()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    colors = ['green', 'yellowgreen', 'orange', 'red']
    ax1.pie(category_stats['count'], labels=category_stats['delay_category'], 
            autopct='%1.1f%%', colors=colors, startangle=90)
    ax1.set_title('Распределение категорий задержек', fontsize=12, fontweight='bold')
    
    # Барчарт для той же статистики
    ax2.bar(category_stats['delay_category'], category_stats['count'], 
            color=colors, edgecolor='black')
    ax2.set_xlabel('Категория задержки', fontsize=12)
    ax2.set_ylabel('Количество рейсов', fontsize=12)
    ax2.set_title('Количество рейсов по категориям', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'delay_categories.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ Сохранён: plots/delay_categories.png")
    
    # Итог
    print("\n" + "="*60)
    print("✅ ВСЕ ГРАФИКИ СОЗДАНЫ!")
    print(f"📁 Графики сохранены в папке: {plots_dir}")
    print("\nСозданные графики:")
    for img in sorted(plots_dir.glob("*.png")):
        print(f"  • {img.name}")
    print("="*60)
    
    return plots_dir

if __name__ == "__main__":
    create_visualizations()