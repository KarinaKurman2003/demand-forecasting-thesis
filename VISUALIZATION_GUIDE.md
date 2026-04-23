# Руководство по визуализации результатов

All visualizations are generated automatically by running:
python tools/run_full_pipeline.py

## Быстрый старт

### Запуск полного пайплайна

Самый простой способ - запустить всё одной командой:

```bash
python tools/run_full_pipeline.py
```

Это выполнит:
1. Построение data mart из сырых данных
2. Обучение моделей для горизонтов 1, 2, 4, 8 недель
3. Генерацию всех визуализаций
4. Создание красивого HTML-отчета

После завершения откройте `reports/forecast_report.html` в браузере!

---

## Инструменты визуализации

### 1. `visualize_results.py` - Генерация графиков

Создает 5 типов визуализаций:

```bash
python tools/visualize_results.py
```

**Создаваемые графики:**

- **metrics_comparison_all.png** - Сравнение всех метрик (MAE, RMSE, sMAPE, WAPE) по моделям и горизонтам
- **horizon_degradation.png** - Как меняется качество прогноза с увеличением горизонта
- **model_ranking.png** - Рейтинг моделей по среднему MAE
- **metrics_heatmap.png** - Тепловые карты для быстрого сравнения
- **best_model_per_horizon.png** - Лучшая модель для каждого горизонта

**Вывод в консоль:**
- Лучшие модели по каждому горизонту
- Общий рейтинг моделей
- Статистика деградации качества

---

### 2. `generate_html_report.py` - HTML-отчет

Создает интерактивный HTML-отчет со всеми результатами:

```bash
python tools/generate_html_report.py
```

**Содержимое отчета:**
- Ключевые метрики в красивых карточках
- Таблицы лучших моделей
- Общий рейтинг с медалями
- Все визуализации в одном месте
- Выводы и рекомендации

**Результат:** `reports/forecast_report.html`

---

### 3. `compare_horizons.py` - Консольное сравнение

Быстрое сравнение метрик в консоли:

```bash
python tools/compare_horizons.py
```

**Вывод:**
- Таблицы MAE, RMSE, WAPE по моделям и горизонтам
- Лучшая модель для каждого горизонта

---

### 4. `run_full_pipeline.py` - Полный пайплайн

Запускает весь процесс от начала до конца:

```bash
python tools/run_full_pipeline.py
```

**Этапы:**
1. Построение data mart
2. Обучение моделей (4 горизонта)
3. Генерация визуализаций
4. Создание HTML-отчета

---

## Описание визуализаций

### 1. Сравнение метрик (metrics_comparison_all.png)

Четыре графика с барами, показывающие:
- MAE по моделям и горизонтам
- RMSE по моделям и горизонтам
- sMAPE по моделям и горизонтам
- WAPE по моделям и горизонтам

**Как читать:** Чем ниже столбец, тем лучше модель.

---

### 2. Деградация качества (horizon_degradation.png)

Два линейных графика:
- MAE vs Горизонт прогноза
- WAPE vs Горизонт прогноза

**Как читать:** Показывает, как ухудшается качество прогноза при увеличении горизонта.

---

### 3. Рейтинг моделей (model_ranking.png)

Горизонтальный bar chart с цветовым градиентом:
- Зеленый = лучше
- Красный = хуже

**Как читать:** Модели отсортированы по среднему MAE (все горизонты).

---

### 4. Тепловые карты (metrics_heatmap.png)

Четыре heatmap для быстрого сравнения:
- Светлые ячейки = хуже
- Темные ячейки = лучше

**Как читать:** Позволяет быстро найти лучшие комбинации модель-горизонт.

---

### 5. Лучшие модели (best_model_per_horizon.png)

Bar chart с лучшей моделью для каждого горизонта.

**Как читать:** Показывает победителя для каждого горизонта прогнозирования.

---

## Кастомизация

### Изменение цветов

В `visualize_results.py` измените:

```python
COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F']
```

### Изменение размера графиков

```python
plt.rcParams['figure.figsize'] = (14, 8)  # ширина, высота
```

### Изменение DPI (качество)

```python
plt.savefig(output_path, dpi=300, bbox_inches='tight')  # увеличьте dpi для лучшего качества
```

---

## Структура результатов

```
demand_forecasting_example/
├── results/
│   └── metrics/
│       ├── metrics_h1_overall.csv
│       ├── metrics_h2_overall.csv
│       ├── metrics_h4_overall.csv
│       └── metrics_h8_overall.csv
├── reports/
│   ├── figures/
│   │   ├── metrics_comparison_all.png
│   │   ├── horizon_degradation.png
│   │   ├── model_ranking.png
│   │   ├── metrics_heatmap.png
│   │   └── best_model_per_horizon.png
│   └── forecast_report.html
└── tools/
    ├── run_full_pipeline.py
    ├── visualize_results.py
    ├── generate_html_report.py
    └── compare_horizons.py
```

---

## Рекомендуемый workflow

1. **Первый запуск:**
   ```bash
   python tools/run_full_pipeline.py
   ```

2. **Просмотр результатов:**
   - Откройте `reports/forecast_report.html` в браузере
   - Изучите графики в `reports/figures/`

3. **Быстрое сравнение в консоли:**
   ```bash
   python tools/compare_horizons.py
   ```

4. **Обновление визуализаций после изменений:**
   ```bash
   python tools/visualize_results.py
   python tools/generate_html_report.py
   ```

---

## Советы

- **HTML-отчет** - лучший способ представить результаты коллегам
- **Консольный вывод** - для быстрой проверки во время разработки
- **Графики PNG** - для вставки в презентации и документы
- Все инструменты работают независимо - можно запускать по отдельности

---

## Результат
Интерактивный HTML-отчет с градиентами и анимациями  
Подробная статистика в консоли  
Таблицы с рейтингами и медалями  
