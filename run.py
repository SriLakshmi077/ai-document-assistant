"""
Unified CLI launcher for the AI Document / Knowledge Assistant.
Usage:
    python run.py backend    # Run FastAPI REST API server (http://127.0.0.1:8000)
    python run.py ui         # Run Streamlit Web Application (http://127.0.0.1:8501)
    python run.py test       # Run comprehensive test suite
"""

import sys
import subprocess
import os


def print_banner():
    print("=" * 70)
    print("  📚 AI Document / Knowledge Assistant (RAG System)")
    print("  Innovation Hacks AI Internship 2026 — Week 02")
    print("=" * 70)


def run_backend():
    print_banner()
    print("🚀 Starting FastAPI REST API backend on http://127.0.0.1:8000 ...")
    print("📖 Interactive Swagger API Docs: http://127.0.0.1:8000/docs")
    subprocess.run([sys.executable, "-m", "uvicorn", "rag_backend.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload"])


def run_ui():
    print_banner()
    print("🌟 Starting Streamlit Web Interface on http://localhost:8501 ...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py"])


def run_tests():
    print_banner()
    print("🧪 Running Pytest Test Suite...")
    subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"])


def main():
    if len(sys.argv) < 2:
        print_banner()
        print("Usage:")
        print("  python run.py backend    - Start FastAPI REST API server")
        print("  python run.py ui         - Start Streamlit Web UI")
        print("  python run.py test       - Run test suite")
        print("\nDefaulting to launching Streamlit UI...\n")
        run_ui()
        return

    cmd = sys.argv[1].lower()
    if cmd == "backend":
        run_backend()
    elif cmd in {"ui", "frontend"}:
        run_ui()
    elif cmd in {"test", "tests"}:
        run_tests()
    else:
        print(f"Unknown command: '{cmd}'. Choose from: 'backend', 'ui', 'test'.")


if __name__ == "__main__":
    main()
