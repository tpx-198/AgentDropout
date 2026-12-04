"""Set up a local Python environment and start the AD-L evaluation platform."""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"
ENVIRONMENT = ROOT / ".venv"


def ensure_environment():
    python = ENVIRONMENT / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        print("正在创建项目 Python 环境 .venv…", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(ENVIRONMENT)], check=True, cwd=ROOT)
    marker = ENVIRONMENT / ".adl-requirements"
    fingerprint = hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()
    if marker.is_file() and marker.read_text(encoding="utf-8") == fingerprint:
        return python

    print("正在安装评测平台依赖。首次启动需要联网下载…", flush=True)
    pip = [str(python), "-m", "pip", "--disable-pip-version-check", "install"]
    if sys.platform in {"linux", "win32"} and platform.machine().lower() in {"x86_64", "amd64"}:
        # Install the CPU build first to avoid downloading CUDA runtimes for local evaluation.
        torch_requirement = next(line for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
                                 if line.startswith("torch=="))
        subprocess.run([*pip, "--index-url", "https://download.pytorch.org/whl/cpu", torch_requirement],
                       check=True, cwd=ROOT)
    subprocess.run([*pip, "-r", str(REQUIREMENTS)], check=True, cwd=ROOT)
    marker.write_text(fingerprint, encoding="utf-8")
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", type=int, default=8765, help="Local platform port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Start the platform without opening a browser")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if sys.implementation.name != "cpython" or not (3, 10) <= sys.version_info[:2] <= (3, 12):
        parser.exit(1, "请使用 CPython 3.10–3.12 启动平台，推荐 Python 3.11。\n")
    if sys.platform == "darwin" and platform.machine() == "x86_64":
        parser.exit(1, "此 Python 使用 Intel 架构。Apple Silicon 请使用 arm64 Python。Intel Mac 请使用 README 中的 Conda 安装方式。\n")
    try:
        python = ensure_environment()
    except (OSError, subprocess.CalledProcessError):
        parser.exit(1, "未能完成依赖安装，请查看上方错误。Linux 如缺少 venv，请先安装发行版的 Python venv 组件。\n")
    command = [str(python), "-B", str(ROOT / "platform_server.py"), "--port", str(args.port)]
    if args.no_browser:
        command.append("--no-browser")
    try:
        return subprocess.call(command, cwd=ROOT)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
