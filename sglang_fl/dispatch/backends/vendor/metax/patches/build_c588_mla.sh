#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mxcc -x maca -offload-arch native -O3 -std=c++17 -fPIC -shared -lmcblas c588_mla.cpp -o libc588_mla.so --maca-path="${MACA_PATH:-/opt/maca}"
