# syntax=docker/dockerfile:1
# Ubuntu 22.04 as requested
# FROM ubuntu:22.04
FROM nvcr.io/nvidia/pytorch:25.08-py3

ENV DEBIAN_FRONTEND=noninteractive

# Base tools for C++/Bazel builds + quality-of-life
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git zsh tmux build-essential pkg-config \
    unzip zip rsync file \
    python3-minimal python3-venv python3-pip \
    openjdk-17-jdk-headless \
    clang clang-format clang-tidy gdb cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Bazelisk (manages Bazel versions per .bazelversion)
RUN curl -fsSL https://github.com/bazelbuild/bazelisk/releases/latest/download/bazelisk-linux-arm64 -o /usr/local/bin/bazel \
 && chmod +x /usr/local/bin/bazel

# Install uv system-wide
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh



# -------- Create non-root user --------
ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=$USER_UID
RUN set -eux; \
    if getent group "$USER_GID" >/dev/null 2>&1; then \
        existing_group="$(getent group "$USER_GID" | cut -d: -f1)"; \
        if [ "$existing_group" != "$USERNAME" ]; then \
            groupmod --new-name "$USERNAME" "$existing_group"; \
        fi; \
    else \
        groupadd --gid "$USER_GID" "$USERNAME"; \
    fi; \
    if id -u "$USERNAME" >/dev/null 2>&1; then \
        usermod --gid "$USER_GID" --shell /usr/bin/zsh "$USERNAME"; \
    elif getent passwd "$USER_UID" >/dev/null 2>&1; then \
        existing_user="$(getent passwd "$USER_UID" | cut -d: -f1)"; \
        usermod --login "$USERNAME" --move-home --home "/home/$USERNAME" --shell /usr/bin/zsh "$existing_user"; \
        usermod --gid "$USER_GID" "$USERNAME"; \
    else \
        useradd --uid "$USER_UID" --gid "$USER_GID" -m -s /usr/bin/zsh "$USERNAME"; \
    fi; \
    apt-get update; \
    apt-get install -y sudo; \
    rm -rf /var/lib/apt/lists/*; \
    echo "$USERNAME ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/$USERNAME"; \
    chmod 0440 "/etc/sudoers.d/$USERNAME"

# Switch to the user for everything else
USER dev
WORKDIR /workspaces
SHELL ["/usr/bin/zsh", "-lc"]
