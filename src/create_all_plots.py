# src\create_all_plots.py - Создание всех графиков для отчёта
import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# Настройка стиля
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Путь к данным
SILVER_DIR = Path(__file__).parent.parent / "data" / "silver"
PLOTS_DIR = Path(__file__).parent.parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

def create_all_plots():
    """Создание всех графиков для лабораторной работы"""
    
    print("Загрузка данных...")
    silver_path = SILVER_DIR / "flights_silver"
    df = pl.read_delta(str(silver_path))
    df_pd = df.to_pandas()
    
    print(f"Загружено {len(df_pd):,} записей")
    
    # ================================================================
    # ГРАФИК 1: Распределение задержек
    # ================================================================
    print("1. Создание графика распределения задержек...")
    fig, ax = plt.subplots(figsize=(12, 6))
    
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
    ax.set_title('Распределение задержек рейсов\n(2024 год, январь)', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / '01_distribution_delays.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 01_distribution_delays.png")
    
    # ================================================================
    # ГРАФИК 2: Задержки по дням недели
    # ================================================================
    print("2. Создание графика задержек по дням недели...")
    day_names = ['Понедельник', 'Вторник', 'Среда', 'Четверг', 'Пятница', 'Суббота', 'Воскресенье']
    day_names_short = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
    
    daily_stats = df.group_by('DayOfWeek').agg([
        pl.mean('ArrDelay').alias('mean_delay'),
        pl.median('ArrDelay').alias('median_delay'),
        (pl.col('is_delayed').mean() * 100).alias('delay_percentage')
    ]).sort('DayOfWeek').to_pandas()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    colors1 = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, 7))
    bars1 = ax1.bar(day_names_short, daily_stats['mean_delay'], color=colors1, edgecolor='black', linewidth=1.5)
    ax1.set_xlabel('День недели', fontsize=12)
    ax1.set_ylabel('Средняя задержка (минуты)', fontsize=12)
    ax1.set_title('Средняя задержка по дням недели', fontsize=12, fontweight='bold')
    ax1.axhline(y=df_pd['ArrDelay'].mean(), color='red', linestyle='--', alpha=0.7, label=f'Общая средняя: {df_pd["ArrDelay"].mean():.1f} мин')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars1, daily_stats['mean_delay']):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}', 
                ha='center', va='bottom', fontsize=10)
    
    colors2 = plt.cm.RdYlGn(np.linspace(0.3, 0.9, 7))
    bars2 = ax2.bar(day_names_short, daily_stats['delay_percentage'], color=colors2, edgecolor='black', linewidth=1.5)
    ax2.set_xlabel('День недели', fontsize=12)
    ax2.set_ylabel('Процент задержек (>15 мин)', fontsize=12)
    ax2.set_title('Доля задержек по дням недели', fontsize=12, fontweight='bold')
    ax2.axhline(y=df_pd['is_delayed'].mean() * 100, color='red', linestyle='--', alpha=0.7, 
                label=f'Общий процент: {(df_pd["is_delayed"].mean() * 100):.1f}%')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars2, daily_stats['delay_percentage']):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}%', 
                ha='center', va='bottom', fontsize=10)
    
    plt.suptitle('Анализ задержек по дням недели', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / '02_delays_by_weekday.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 02_delays_by_weekday.png")
    
    # ================================================================
    # ГРАФИК 3: Задержки по часам (линейный график)
    # ================================================================
    print("3. Создание графика задержек по часам...")
    hourly_stats = df.group_by('dep_hour').agg([
        pl.mean('ArrDelay').alias('mean_delay'),
        pl.len().alias('count'),
        (pl.col('is_delayed').mean() * 100).alias('delay_percentage')
    ]).sort('dep_hour').to_pandas()
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    
    # Линия средней задержки
    ax1.plot(hourly_stats['dep_hour'], hourly_stats['mean_delay'], 
             marker='o', linewidth=2.5, markersize=8, color='steelblue', label='Средняя задержка')
    ax1.fill_between(hourly_stats['dep_hour'], hourly_stats['mean_delay'], alpha=0.3, color='steelblue')
    
    # Отметим часы пик
    ax1.axvspan(7, 9, alpha=0.2, color='red', label='Утренний пик')
    ax1.axvspan(16, 19, alpha=0.2, color='orange', label='Вечерний пик')
    
    ax1.axhline(y=df_pd['ArrDelay'].mean(), color='red', linestyle='--', linewidth=1.5, 
                label=f'Общая средняя: {df_pd["ArrDelay"].mean():.1f} мин')
    ax1.set_xlabel('Час вылета', fontsize=12)
    ax1.set_ylabel('Средняя задержка (минуты)', fontsize=12)
    ax1.set_title('Зависимость средней задержки от времени вылета', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Столбцы процента задержек
    colors = plt.cm.RdYlGn_r(np.linspace(0, 1, len(hourly_stats)))
    bars = ax2.bar(hourly_stats['dep_hour'], hourly_stats['delay_percentage'], 
                   color=colors, edgecolor='black', alpha=0.8)
    ax2.set_xlabel('Час вылета', fontsize=12)
    ax2.set_ylabel('Процент задержек (%)', fontsize=12)
    ax2.set_title('Доля задержек по часам вылета', fontsize=12, fontweight='bold')
    ax2.axhline(y=df_pd['is_delayed'].mean() * 100, color='red', linestyle='--', linewidth=1.5,
                label=f'Общий процент: {(df_pd["is_delayed"].mean() * 100):.1f}%')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Анализ задержек по часам вылета', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / '03_delays_by_hour.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 03_delays_by_hour.png")
    
    # ================================================================
    # ГРАФИК 4: Boxplot задержек по часам
    # ================================================================
    print("4. Создание boxplot...")
    fig, ax = plt.subplots(figsize=(16, 6))
    
    boxplot_data = []
    hours = []
    for hour in range(5, 23):
        hour_data = df_pd[df_pd['dep_hour'] == hour]['ArrDelay'].clip(-30, 120)
        if len(hour_data) > 50:
            boxplot_data.append(hour_data)
            hours.append(hour)
    
    bp = ax.boxplot(boxplot_data, labels=hours, patch_artist=True)
    
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(plt.cm.RdYlGn_r(i / len(hours)))
        patch.set_alpha(0.7)
    
    ax.axhline(y=0, color='green', linestyle='--', linewidth=2, label='Вовремя')
    ax.axhline(y=15, color='red', linestyle='--', linewidth=2, label='Порог задержки (15 мин)')
    ax.axhline(y=df_pd['ArrDelay'].mean(), color='orange', linestyle='-', linewidth=2, 
               label=f'Средняя: {df_pd["ArrDelay"].mean():.1f} мин')
    
    ax.set_xlabel('Час вылета', fontsize=12)
    ax.set_ylabel('Задержка (минуты)', fontsize=12)
    ax.set_title('Распределение задержек по часам вылета (Boxplot)\nПоказаны медиана, квартили и выбросы', 
                 fontsize=12, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / '04_boxplot_delays_by_hour.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 04_boxplot_delays_by_hour.png")
    
    # ================================================================
    # ГРАФИК 5: Тепловая карта (день недели × час)
    # ================================================================
    print("5. Создание тепловой карты...")
    pivot_data = df.group_by(['DayOfWeek', 'dep_hour']).agg([
        pl.mean('ArrDelay').alias('mean_delay')
    ]).to_pandas()
    
    heatmap_data = pivot_data.pivot(index='DayOfWeek', columns='dep_hour', values='mean_delay')
    heatmap_data = heatmap_data.reindex(range(1, 8))
    heatmap_data = heatmap_data[[c for c in heatmap_data.columns if 5 <= c <= 22]]
    
    fig, ax = plt.subplots(figsize=(16, 7))
    im = ax.imshow(heatmap_data.values, cmap='RdYlGn_r', aspect='auto', interpolation='nearest')
    
    ax.set_xticks(range(len(heatmap_data.columns)))
    ax.set_xticklabels(heatmap_data.columns)
    ax.set_yticks(range(len(heatmap_data.index)))
    ax.set_yticklabels(['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс'])
    
    # Добавим значения в ячейки
    for i in range(len(heatmap_data.index)):
        for j in range(len(heatmap_data.columns)):
            if not np.isnan(heatmap_data.values[i, j]):
                text = ax.text(j, i, f'{heatmap_data.values[i, j]:.0f}',
                             ha="center", va="center", color="black", fontsize=9, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax, label='Средняя задержка (минуты)', shrink=0.8)
    ax.set_xlabel('Час вылета', fontsize=12)
    ax.set_ylabel('День недели', fontsize=12)
    ax.set_title('Тепловая карта задержек (день недели × час вылета)\nКрасный - больше задержек, зелёный - меньше', 
                 fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / '05_heatmap_delays.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 05_heatmap_delays.png")
    
    # ================================================================
    # ГРАФИК 6: Категории задержек
    # ================================================================
    print("6. Создание диаграммы категорий задержек...")
    df_with_category = df.with_columns([
        pl.col("ArrDelay").map_elements(
            lambda x: "✅ Вовремя (≤0)" if x <= 0 else
                     "🟢 Малая (1-15)" if x <= 15 else
                     "🟡 Средняя (16-60)" if x <= 60 else "🔴 Большая (>60)",
            return_dtype=pl.String
        ).alias("delay_category")
    ])
    
    category_stats = df_with_category.group_by("delay_category").agg([
        pl.len().alias("count")
    ]).to_pandas()
    
    # Сортируем категории
    category_order = ["✅ Вовремя (≤0)", "🟢 Малая (1-15)", "🟡 Средняя (16-60)", "🔴 Большая (>60)"]
    category_stats = category_stats.set_index('delay_category').reindex(category_order).reset_index()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    colors_pie = ['green', 'lightgreen', 'orange', 'red']
    wedges, texts, autotexts = ax1.pie(category_stats['count'], labels=category_stats['delay_category'], 
                                        autopct='%1.1f%%', colors=colors_pie, startangle=90,
                                        textprops={'fontsize': 11})
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    ax1.set_title('Распределение категорий задержек\n(круговая диаграмма)', fontsize=12, fontweight='bold')
    
    colors_bar = ['green', 'lightgreen', 'orange', 'red']
    bars = ax2.bar(category_stats['delay_category'], category_stats['count'], 
                   color=colors_bar, edgecolor='black', linewidth=2)
    ax2.set_xlabel('Категория задержки', fontsize=12)
    ax2.set_ylabel('Количество рейсов', fontsize=12)
    ax2.set_title('Распределение категорий задержек\n(столбчатая диаграмма)', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, category_stats['count']):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000, f'{val:,}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.suptitle('Анализ категорий задержек рейсов', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / '06_delay_categories.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 06_delay_categories.png")
    
    # ================================================================
    # ГРАФИК 7: Зависимость задержки от расстояния
    # ================================================================
    print("7. Создание графика зависимости задержки от расстояния...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Scatter plot
    sample_df = df_pd.sample(n=min(5000, len(df_pd)), random_state=42)
    ax1.scatter(sample_df['Distance'], sample_df['ArrDelay'], alpha=0.3, c='steelblue', s=10)
    ax1.axhline(y=15, color='red', linestyle='--', linewidth=2, label='Порог задержки')
    ax1.axhline(y=0, color='green', linestyle='--', linewidth=1, alpha=0.5)
    ax1.set_xlabel('Расстояние (мили)', fontsize=12)
    ax1.set_ylabel('Задержка (минуты)', fontsize=12)
    ax1.set_title('Зависимость задержки от расстояния полёта', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Группировка по расстоянию
    df_with_dist = df.with_columns([
        pl.col("Distance").map_elements(
            lambda x: "Короткий (<500)" if x < 500 else
                     "Средний (500-1500)" if x < 1500 else "Длинный (>1500)",
            return_dtype=pl.String
        ).alias("distance_category")
    ])
    
    dist_stats = df_with_dist.group_by("distance_category").agg([
        pl.mean("ArrDelay").alias("avg_delay"),
        (pl.col("is_delayed").mean() * 100).alias("delay_percentage"),
        pl.len().alias("count")
    ]).to_pandas()
    
    x_pos = range(len(dist_stats))
    bars = ax2.bar(x_pos, dist_stats['avg_delay'], color=['lightblue', 'steelblue', 'darkblue'], 
                   edgecolor='black', linewidth=2)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(dist_stats['distance_category'])
    ax2.set_xlabel('Категория расстояния', fontsize=12)
    ax2.set_ylabel('Средняя задержка (минуты)', fontsize=12)
    ax2.set_title('Средняя задержка по категориям расстояния', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, dist_stats['avg_delay']):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f} мин',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.suptitle('Анализ влияния расстояния на задержки', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / '07_delay_by_distance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 07_delay_by_distance.png")
    
    # ================================================================
    # ИТОГ
    # ================================================================
    print("\n" + "="*60)
    print("✅ ВСЕ 7 ГРАФИКОВ СОЗДАНЫ!")
    print(f"📁 Папка с графиками: {PLOTS_DIR}")
    print("\nСписок созданных файлов:")
    for img in sorted(PLOTS_DIR.glob("*.png")):
        size = img.stat().st_size / 1024
        print(f"  📊 {img.name} ({size:.1f} KB)")
    print("="*60)

if __name__ == "__main__":
    create_all_plots()