#!/bin/zsh
cd -- "${0:A:h}" || exit 1
if [[ -n "$ADL_PYTHON" ]]; then
  exec "$ADL_PYTHON" -B launch_platform.py "$@"
fi
for task_python in ./.venv/bin/python python3.11 python3.12 python3.10 python3 python \
  "$HOME/miniconda3/envs/ad-l/bin/python" "$HOME/miniforge3/envs/ad-l/bin/python"; do
  if "$task_python" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 12)))' 2>/dev/null; then
    exec "$task_python" -B launch_platform.py "$@"
  fi
done
print -u2 '请先安装 Python 3.10–3.12，推荐 Python 3.11。'
exit 1
