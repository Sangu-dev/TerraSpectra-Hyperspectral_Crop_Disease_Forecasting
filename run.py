"""TerraSpectra: Single-Command Cross-Platform Project Launcher.

Automates virtual environment setup, dependency verification, dataset/model
bootstrapping, port selection, testing, and launching the Streamlit dashboard.

Usage:
    python run.py              # Bootstrap (if needed) and launch web app
    python run.py --test       # Run automated pytest suite
    python run.py --train      # Retrain models and regenerate evaluation figures
    python run.py --demo       # Run CLI live inference demonstration
    python run.py --check      # Verify Python, dependencies, data, and artifacts
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import venv


PROJECT_ROOT = Path(__file__).resolve().parent
VENV_DIR = PROJECT_ROOT / ".venv"
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"
DEPS_STAMP_FILE = VENV_DIR / ".deps_installed.sha256"

RAW_DATASET = PROJECT_ROOT / "dataset" / "raw" / "wheat_hyperspectral_signatures.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REQUIRED_ARTIFACTS = [
    MODELS_DIR / "best_disease_classifier.joblib",
    MODELS_DIR / "severity_forecaster.joblib",
    MODELS_DIR / "spectral_preprocessor.joblib",
    MODELS_DIR / "feature_extractor.joblib",
    MODELS_DIR / "wavelengths.joblib",
    MODELS_DIR / "band_columns.joblib",
    MODELS_DIR / "model_metadata.json",
]
EVAL_RESULTS = MODELS_DIR / "evaluation_results.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
REQUIRED_FIGURES = [
    FIGURES_DIR / "mean_spectral_signatures.png",
    FIGURES_DIR / "red_edge_derivative_shift.png",
    FIGURES_DIR / "confusion_matrix_best_model.png",
    FIGURES_DIR / "roc_curves.png",
    FIGURES_DIR / "dsi_actual_vs_predicted.png",
    FIGURES_DIR / "feature_importance_classifier.png",
]
STREAMLIT_APP = PROJECT_ROOT / "app" / "streamlit_app.py"


def get_venv_python(venv_dir: Path = VENV_DIR) -> Path:
    """Return the platform-appropriate Python executable inside .venv."""
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _can_execute_python(python_exe: Path) -> bool:
    """Check whether a Python executable can actually be spawned."""
    if not python_exe.exists():
        return False
    try:
        res = subprocess.run(
            [str(python_exe), "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        return res.returncode == 0
    except OSError:
        return False


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_python_version() -> None:
    """Ensure the host Python interpreter is 3.11 or newer."""
    if sys.version_info < (3, 11):
        found = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        raise RuntimeError(
            f"TerraSpectra requires Python 3.11+, but found Python {found} at '{sys.executable}'."
        )


def ensure_venv(recreate: bool = False) -> Path:
    """Create or validate the local .venv and return its Python executable."""
    venv_python = get_venv_python(VENV_DIR)

    if recreate and VENV_DIR.exists():
        print("[TerraSpectra] Removing existing .venv for clean recreation...")
        shutil.rmtree(VENV_DIR)

    if VENV_DIR.exists() and not _can_execute_python(venv_python):
        if sys.executable and "WindowsApps" not in sys.executable:
            print("[TerraSpectra] Existing .venv interpreter is unusable; recreating .venv...")
            shutil.rmtree(VENV_DIR)
        else:
            raise RuntimeError(
                "The existing .venv points to an inaccessible Python executable (e.g. Microsoft Store WindowsApps).\n"
                "Run with a standard python.org Python 3.11+ install and pass `--recreate-venv`."
            )

    if not VENV_DIR.exists():
        print(f"[TerraSpectra] Creating virtual environment at {VENV_DIR}...")
        venv.EnvBuilder(with_pip=True).create(VENV_DIR)

    if not _can_execute_python(venv_python):
        raise RuntimeError(f"Virtual environment Python at '{venv_python}' could not be executed.")

    return venv_python


def _are_requirements_present(venv_python: Path) -> bool:
    """Return True if every package named in requirements.txt is installed in .venv."""
    packages: list[str] = []
    for raw_line in REQUIREMENTS_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        for sep in ("~=", "==", ">=", "<=", "!=", ">", "<"):
            if sep in line:
                line = line.split(sep, 1)[0].strip()
                break
        if line:
            packages.append(line)

    probe = (
        "import importlib.metadata as m, sys\n"
        "missing = []\n"
        "for pkg in sys.argv[1:]:\n"
        "    try:\n"
        "        m.version(pkg)\n"
        "    except m.PackageNotFoundError:\n"
        "        missing.append(pkg)\n"
        "sys.exit(1 if missing else 0)\n"
    )
    res = subprocess.run(
        [str(venv_python), "-c", probe, *packages],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return res.returncode == 0


def ensure_dependencies(venv_python: Path, force_install: bool = False) -> None:
    """Install requirements.txt into .venv only when missing or modified."""
    if not REQUIREMENTS_FILE.exists():
        raise FileNotFoundError(f"Missing requirements manifest at {REQUIREMENTS_FILE}")

    current_hash = _file_sha256(REQUIREMENTS_FILE)
    recorded_hash = DEPS_STAMP_FILE.read_text(encoding="utf-8").strip() if DEPS_STAMP_FILE.exists() else ""

    if not force_install and current_hash == recorded_hash:
        return

    if not force_install and _are_requirements_present(venv_python):
        DEPS_STAMP_FILE.write_text(current_hash, encoding="utf-8")
        return

    print("[TerraSpectra] Installing / syncing Python dependencies from requirements.txt...")
    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)],
        cwd=PROJECT_ROOT,
        check=True,
    )
    DEPS_STAMP_FILE.write_text(current_hash, encoding="utf-8")


def run_step(venv_python: Path, args: list[str], label: str) -> None:
    """Run a Python command inside .venv from PROJECT_ROOT."""
    print(f"[TerraSpectra] {label}...")
    subprocess.run([str(venv_python), *args], cwd=PROJECT_ROOT, check=True)


def ensure_artifacts(venv_python: Path, force_retrain: bool = False) -> None:
    """Ensure raw dataset, trained models, and evaluation figures exist."""
    if not RAW_DATASET.exists():
        run_step(
            venv_python,
            [str(PROJECT_ROOT / "scripts" / "generate_hyperspectral_dataset.py")],
            "Generating calibrated wheat hyperspectral dataset",
        )

    missing_models = any(not path.exists() for path in REQUIRED_ARTIFACTS)
    if force_retrain or missing_models:
        run_step(venv_python, ["-m", "src.train"], "Training models & serializing artifacts")

    missing_eval = (not EVAL_RESULTS.exists()) or any(not path.exists() for path in REQUIRED_FIGURES)
    if force_retrain or missing_models or missing_eval:
        run_step(venv_python, ["-m", "src.evaluate"], "Running evaluation & generating diagnostic figures")


def find_available_port(preferred_port: int, max_attempts: int = 20) -> int:
    """Return preferred_port if free on localhost, otherwise the next available port."""
    for offset in range(max_attempts):
        candidate = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", candidate)) != 0:
                return candidate
    return preferred_port


def parse_args() -> argparse.Namespace:
    default_port = int(os.environ.get("TERRASPECTRA_PORT", "8501"))
    parser = argparse.ArgumentParser(description="TerraSpectra single-command launcher")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--test", action="store_true", help="Run automated pytest test suite")
    group.add_argument("--train", action="store_true", help="Retrain models and regenerate evaluation figures")
    group.add_argument("--demo", action="store_true", help="Run CLI inference demonstration script")
    group.add_argument("--check", action="store_true", help="Verify environment, dataset, and artifacts only")
    group.add_argument("--install-only", action="store_true", help="Create .venv and install dependencies only")

    parser.add_argument("--port", type=int, default=default_port, help="Preferred Streamlit port (default: 8501)")
    parser.add_argument("--no-browser", action="store_true", help="Launch Streamlit in headless mode")
    parser.add_argument("--recreate-venv", action="store_true", help="Delete and rebuild .venv before running")
    parser.add_argument("--sync-deps", action="store_true", help="Force pip install from requirements.txt")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_python_version()

    venv_python = ensure_venv(recreate=args.recreate_venv)
    ensure_dependencies(venv_python, force_install=args.sync_deps or args.recreate_venv)

    if args.install_only:
        print("[TerraSpectra] Environment and dependencies are ready.")
        return 0

    if args.train:
        ensure_artifacts(venv_python, force_retrain=True)
        print("[TerraSpectra] Training and evaluation completed.")
        return 0

    ensure_artifacts(venv_python, force_retrain=False)

    if args.check:
        print("[TerraSpectra] All environment, dataset, model, and figure checks passed.")
        return 0

    if args.test:
        run_step(venv_python, ["-m", "pytest", "tests/", "-v"], "Running pytest suite")
        return 0

    if args.demo:
        run_step(venv_python, [str(PROJECT_ROOT / "scripts" / "demo_inference.py")], "Running CLI inference demo")
        return 0

    port = find_available_port(args.port)
    if port != args.port:
        print(f"[TerraSpectra] Port {args.port} is busy; switching to port {port}.")

    headless_flag = "true" if args.no_browser else "false"
    print(f"[TerraSpectra] Launching Streamlit dashboard at http://localhost:{port} ...")
    subprocess.run(
        [
            str(venv_python),
            "-m",
            "streamlit",
            "run",
            str(STREAMLIT_APP),
            "--server.port",
            str(port),
            "--server.headless",
            headless_flag,
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"[TerraSpectra] Command failed with exit code {exc.returncode}.", file=sys.stderr)
        raise SystemExit(exc.returncode)
    except Exception as exc:
        print(f"[TerraSpectra] Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
