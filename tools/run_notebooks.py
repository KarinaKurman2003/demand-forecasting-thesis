"""Запуск Jupyter ноутбуков с выполнением всех ячеек.

Выполняет ноутбуки и сохраняет результаты с суффиксом _executed.
"""

import subprocess
import sys
from pathlib import Path


def run_notebook(notebook_path: Path, output_dir: Path) -> bool:
    """Запуск одного ноутбука."""
    try:
        output_name = notebook_path.stem + "_executed" + notebook_path.suffix
        output_path = output_dir / output_name
        
        print(f"\n{'='*80}")
        print(f"▶️  Запуск: {notebook_path.name}")
        print(f"{'='*80}")
        
        cmd = [
            "jupyter", "nbconvert",
            "--to", "notebook",
            "--execute",
            "--output", str(output_path.absolute()),
            str(notebook_path.absolute())
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600  # 10 минут таймаут
        )
        
        if result.returncode != 0:
            print(f"\n❌ Ошибка при выполнении {notebook_path.name}:")
            print(result.stderr)
            return False
        
        print(f"✅ Успешно выполнен: {notebook_path.name}")
        print(f"   Результат сохранен: {output_path}")
        return True
        
    except subprocess.TimeoutExpired:
        print(f"\n⏱️  Таймаут при выполнении {notebook_path.name}")
        return False
    except FileNotFoundError:
        print(f"\n❌ Jupyter не найден. Установите: pip install jupyter nbconvert")
        return False
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        return False


def check_jupyter_installed() -> bool:
    """Проверка установки Jupyter."""
    try:
        result = subprocess.run(
            ["jupyter", "--version"],
            capture_output=True,
            text=True
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False


def main():
    try:
        root_dir = Path(__file__).parent.parent
        notebooks_dir = root_dir / "notebooks"
        output_dir = notebooks_dir
        
        print("\n" + "="*80)
        print("📓 ЗАПУСК JUPYTER НОУТБУКОВ".center(80))
        print("="*80)
        
        # Проверка Jupyter
        if not check_jupyter_installed():
            print("\n❌ Jupyter не установлен!")
            print("\n💡 Установите Jupyter:")
            print("   pip install jupyter nbconvert ipykernel")
            sys.exit(1)
        
        print("\n✅ Jupyter установлен")
        
        # Поиск всех ноутбуков
        notebooks = sorted(notebooks_dir.glob("*.ipynb"))
        
        # Исключаем уже выполненные ноутбуки
        notebooks = [nb for nb in notebooks if "_executed" not in nb.name]
        
        if not notebooks:
            print("\n⚠️  Ноутбуки не найдены в папке notebooks/")
            sys.exit(0)
        
        print(f"\n📋 Найдено ноутбуков: {len(notebooks)}")
        for nb in notebooks:
            print(f"   • {nb.name}")
        
        # Запуск каждого ноутбука
        results = {}
        for notebook in notebooks:
            success = run_notebook(notebook, output_dir)
            results[notebook.name] = success
        
        # Итоговая сводка
        print("\n" + "="*80)
        print("📊 ИТОГИ ВЫПОЛНЕНИЯ".center(80))
        print("="*80)
        
        success_count = sum(results.values())
        total_count = len(results)
        
        for name, success in results.items():
            status = "✅" if success else "❌"
            print(f"  {status} {name}")
        
        print(f"\n📈 Успешно: {success_count}/{total_count}")
        
        if success_count == total_count:
            print("\n🎉 Все ноутбуки успешно выполнены!")
            print(f"\n💾 Результаты сохранены в: {output_dir}")
            sys.exit(0)
        else:
            print(f"\n⚠️  Выполнено с ошибками: {total_count - success_count} ноутбуков")
            sys.exit(1)
        
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
