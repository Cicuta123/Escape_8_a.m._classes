#!/bin/bash
set -e
cd -- "$(dirname -- "$0")"

if [[ $(uname -s) != Darwin ]]; then
    echo 'Play.command is for macOS. On Windows, run Play.cmd.' >&2
    exit 1
fi

macos_version=$(sw_vers -productVersion)
if (( ${macos_version%%.*} < 13 )); then
    echo 'This game requires macOS 13 or later with the current OpenCV package.' >&2
    exit 1
fi

venv=.venv-macos
python="$venv/bin/python"
if [[ ! -x "$python" ]]; then
    interpreter=$(command -v python3.11 || true)
    if [[ -z "$interpreter" ]]; then
        interpreter=/Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11
    fi
    if [[ ! -x "$interpreter" ]]; then
        echo 'Install 64-bit Python 3.11 from https://www.python.org/downloads/macos/ and run this launcher again.' >&2
        exit 1
    fi
    "$interpreter" -m venv "$venv"
fi

if ! "$python" -c 'import struct, sys; sys.exit(sys.version_info[:2] != (3, 11) or struct.calcsize("P") != 8)'; then
    echo 'Rename .venv-macos and rerun Play.command using 64-bit Python 3.11.' >&2
    exit 1
fi

if ! cmp -s requirements.txt "$venv/installed-requirements.txt"; then
    "$python" -m pip install --upgrade --only-binary=:all: -r requirements.txt
    cp requirements.txt "$venv/installed-requirements.txt"
fi

model=models/hand_landmarker.task
if [[ ! -s "$model" ]]; then
    mkdir -p models
    curl --fail --location --retry 2 --output "$model.download" \
        'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    mv -- "$model.download" "$model"
fi

export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
exec "$python" main.py
