#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
if [ "$(uname -s)" = Linux ]; then
 .venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
fi
.venv/bin/python -m pip install .
.venv/bin/python -m raumspur demo --out runtime/local-demo
printf '%s\n' 'Open runtime/local-demo/result/index.html in your browser.'
