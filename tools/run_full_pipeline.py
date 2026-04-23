"""Запуск полного пайплайна прогнозирования с визуализацией.

Выполняет все этапы:
1. Построение data mart
2. Обучение моделей для всех горизонтов
3. Генерация визуализаций
4. Создание HTML-отчета
"""

import subprocess
import sys
from pathlib import Path


def run_command(cmd: list[str], cwd: Path, description: str):
    """Выполнение команды с красивым выводом."""
    print(f"\n{'='*80}")
    print(f"▶️  {description}")
    print(f"{'='*80}")
    
    result = subprocess.run(cmd, cwd=cwd, capture_output=False, text=True)
    
    if result.returncode != 0:
        print(f"\n❌ Ошибка при выполнении: {description}")
        sys.exit(1)
    
    print(f"✅ Завершено: {description}")


def main():
    try:
        root_dir = Path(__file__).parent.parent
        
        print("\n" + "="*80)
        print("🚀 ЗАПУСК ПОЛНОГО ПАЙПЛАЙНА ПРОГНОЗИРОВАНИЯ".center(80))
        print("="*80)
        
        total_steps = 7

        # 1. Построение data mart
        run_command(
            ["python", "src/demand_forecasting/data/build_mart.py",
             "--raw-path", "data/raw/amazon_sales_dataset_2019_2024_corrected.xlsx",
             "--output-path", "data/marts/mart_weekly_cat_region.csv",
             "--diagnostics-dir", "results/diagnostics"],
            root_dir,
            f"Шаг 1/{total_steps}: Построение data mart"
        )
        
        # 2-5. Обучение моделей для разных горизонтов
        horizons = [1, 2, 4, 8]
        for idx, h in enumerate(horizons, 2):
            run_command(
                ["python", "src/demand_forecasting/models/train.py",
                 "--mart-path", "data/marts/mart_weekly_cat_region.csv",
                 "--horizon", str(h),
                 "--test-weeks", "26",
                 "--out-dir", "results/metrics",
                 "--diagnostics-dir", "results/diagnostics",
                 "--forecasts-dir", "results/forecasts"],
                root_dir,
                f"Шаг {idx}/{total_steps}: Обучение моделей (горизонт {h} недель)"
            )
        
        # 6. Генерация визуализаций
        run_command(
            ["python", "tools/visualize_results.py"],
            root_dir,
            f"Шаг 6/{total_steps}: Генерация визуализаций"
        )
        
        # 7. Генерация HTML-отчета
        run_command(
            ["python", "tools/generate_html_report.py"],
            root_dir,
            f"Шаг 7/{total_steps}: Создание финального HTML-отчета"
        )
        
        print("\n" + "="*80)
        print("🎉 ПАЙПЛАЙН УСПЕШНО ЗАВЕРШЕН!".center(80))
        print("="*80)
        
        report_path = root_dir / "reports" / "forecast_report.html"
        print(f"\n📊 Результаты:")
        print(f"   • Метрики: results/metrics/")
        print(f"   • Графики: reports/figures/")
        print(f"   • HTML-отчет: {report_path}")
        print(f"\n💡 Откройте HTML-отчет в браузере для просмотра всех результатов!")
        print("\n")
        
        sys.exit(0)
        
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
