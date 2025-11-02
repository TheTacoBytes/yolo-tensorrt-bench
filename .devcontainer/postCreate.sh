#!/usr/bin/env bash
set -euo pipefail
SKEL="/opt/host-skel"
ME=$(id -un)

copy_if_missing() {
  local f="$1"
  [[ -e "$SKEL/$f" && ! -e "$HOME/$f" ]] || return 0
  if [[ -d "$SKEL/$f" ]]; then rsync -a "$SKEL/$f" "$HOME/"; else cp -a "$SKEL/$f" "$HOME/$f"; fi
}

if [[ -d "$SKEL" ]]; then
  copy_if_missing ".zshrc"
  copy_if_missing ".p10k.zsh"
  copy_if_missing ".oh-my-zsh"
  copy_if_missing ".tmux.conf"
  chown -R "$ME:$ME" "$HOME/.zshrc" "$HOME/.p10k.zsh" "$HOME/.oh-my-zsh" "$HOME/.tmux.conf" 2>/dev/null || true
fi

echo "[postCreate] skel seeding complete."
