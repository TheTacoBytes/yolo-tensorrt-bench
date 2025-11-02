#!/usr/bin/env python3
import ctypes, sys
try:
    ctypes.CDLL("libcuda.so.1")
    print("CUDA driver OK: libcuda.so.1 loaded")
except OSError as e:
    print(f"CUDA driver probe failed: {e}", file=sys.stderr)
    sys.exit(1)
