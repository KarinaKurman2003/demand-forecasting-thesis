"""Безопасный запуск ноутбуков с проверкой зависимостей.

Проверяет наличие всех необходимых пакетов перед запуском.
"""

import subprocess
import sys
from pathlib import Path


def check_package_installed(package: str) -> bool:
    """Проверка установки пакета."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "show", package],
            capture_output=True,
            text=True
        )
        return result.returncode == 0
    except Exception:
        return False


def install_notebook_dependencies():
    """Установка зависимостей для ноутбуков."""
    required = ["jupyter", "nbconvert", "ipykernel", "openpyxl"]
    missing = [pkg for pkg in required if not check_package_installed(pkg)]
    
    if not missing:
        print("✅ Все зависимости установлены")
        return True
    
    print(f"\n📦 Необходимо установить: {', '.join(missing)}")
    print("\n💡 Установка зависимостей...")
    
    try:
        cmd = [sys.executable, "-m", "pip", "install"] + missing
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Зависимости успешно установлены")
            return True
        else:
            print(f"❌ Ошибка установки:\n{result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return False


def run_notebook_with_papermill(notebook_path: Path, output_path: Path) -> bool:
    """Запуск ноутбука через papermill (более надежный метод)."""
    try:
        # Проверяем papermill
        if not check_package_installed("papermill"):
            print("📦 Установка papermill...")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "papermill"],
                capture_output=True
            )
        
        cmd = [
            sys.executable, "-m", "papermill",
            str(notebook_path),
            str(output_path),
            "--log-output",
            "--progress-bar"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        return result.returncode == 0
        
    except Exception as e:
        print(f"❌ Ошибка papermill: {e}")
        return False


def run_notebook_direct(notebook_path: Path, output_path: Path) -> bool:
    """Прямой запуск через nbconvert."""
    try:
        cmd = [
            "jupyter", "nbconvert",
            "--to", "notebook",
            "--execute",
            "--output", str(output_path.absolute()),
            str(notebook_path.absolute()),
            "--ExecutePreprocessor.timeout=600"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        
        if result.returncode != 0:
            print(f"Stderr: {result.stderr}")
            return False
        
        return True
        
    except subprocess.TimeoutExpired:
        print("⏱️  Таймаут выполнения")
        return False
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return False


def main():
    try:
        root_dir = Path(__file__).parent.parent
        notebooks_dir = root_dir / "notebooks"
        
        print("\n" + "="*80)
        print("📓 БЕЗОПАСНЫЙ ЗАПУСК НОУТБУКОВ".center(80))
        print("="*80)
        
        # Проверка и установка зависимостей
        print("\n🔍 Проверка зависимостей...")
        if not install_notebook_dependencies():
            print("\n❌ Не удалось установить зависимости")
            print("💡 Попробуйте вручную: pip install jupyter nbconvert ipykernel openpyxl")
            sys.exit(1)
        
        # Поиск ноутбуков
        notebooks = sorted(notebooks_dir.glob("*.ipynb"))
        notebooks = [nb for nb in notebooks if "_executed" not in nb.name]
        
        if not notebooks:
            print("\n⚠️  Ноутбуки не найдены")
            sys.exit(0)
        
        print(f"\n📋 Найдено ноутбуков: {len(notebooks)}")
        for nb in notebooks:
            print(f"   • {nb.name}")
        
        # Запуск ноутбуков
        results = {}
        
        for notebook in notebooks:
            output_name = notebook.stem + "_executed" + notebook.suffix
            output_path = notebooks_dir / output_name
            
            print(f"\n{'='*80}")
            print(f"▶️  Запуск: {notebook.name}")
            print(f"{'='*80}")
            
            # Пробуем сначала papermill, потом nbconvert
            success = run_notebook_with_papermill(notebook, output_path)
            
            if not success:
                print("⚠️  Papermill не сработал, пробуем nbconvert...")
                success = run_notebook_direct(notebook, output_path)
            
            if success:
                print(f"✅ Успешно: {notebook.name}")
                print(f"   Результат: {output_path}")
            else:
                print(f"❌ Ошибка: {notebook.name}")
            
            results[notebook.name] = success
        
        # Итоги
        print("\n" + "="*80)
        print("📊 ИТОГИ".center(80))
        print("="*80)
        
        for name, success in results.items():
            status = "✅" if success else "❌"
            print(f"  {status} {name}")
        
        success_count = sum(results.values())
        total_count = len(results)
        
        print(f"\n📈 Успешно: {success_count}/{total_count}")
        
        if success_count == total_count:
            print("\n🎉 Все ноутбуки выполнены!")
            sys.exit(0)
        else:
            print(f"\n⚠️  Ошибок: {total_count - success_count}")
            print("\n💡 Совет: Запустите ноутбуки вручную в Jupyter для отладки")
            sys.exit(1)
        
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
