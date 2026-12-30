#!/usr/bin/env bash
# Build the generated project once. Never open a serial port.
set -euo pipefail
cd "$(dirname "$0")"
pin=$1
if [[ $(idf.py --version) != "ESP-IDF v5.3.2" ]]; then
    echo "Expected ESP-IDF v5.3.2" >&2
    exit 1
fi
python -B verify.py "$pin"
export IDF_TARGET=esp32c3
idf.py build
python -B verify.py "$pin" --record
