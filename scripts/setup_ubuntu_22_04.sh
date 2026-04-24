#!/usr/bin/env bash
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

sudo apt-get update
sudo apt-get install -y \
  build-essential \
  cmake \
  curl \
  git \
  libgl1 \
  libglib2.0-0 \
  pkg-config

uv sync --extra dev

cat <<'EOF'
Ubuntu 22.04 setup complete.

RealSense notes:
- Install Intel RealSense SDK/udev rules if the camera is not visible.
- You may need to reconnect the D435i after installing udev rules.

ROS2 notes:
- Use ROS2 Humble on Ubuntu 22.04.
- Source it before ros-publish:
  source /opt/ros/humble/setup.bash
EOF
