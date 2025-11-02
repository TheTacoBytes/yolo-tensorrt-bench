# Jetson Devcontainer Template (C++ Bazel + uv, Ubuntu 22.04)

This devcontainer provides:
- C++ toolchain (gcc/clang, cmake, ninja)
- Bazel via Bazelisk
- Python via uv
- **No CUDA baked in** — the container uses the Jetson host CUDA via NVIDIA Container Toolkit.

## Prereqs on the Jetson host
- Docker installed
- NVIDIA Container Toolkit configured:
  ```bash
  sudo apt update && sudo apt install -y nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
