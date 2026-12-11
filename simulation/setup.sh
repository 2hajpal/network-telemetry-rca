#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
src="${NIKA_SOURCE:-$root/.nika}"
commit=7324960044f7c524d86e4859a07f260a664f79ac
if [[ ! -d "$src" ]]; then
    git clone https://github.com/sands-lab/nika.git "$src"
    git -C "$src" checkout --detach "$commit"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$commit" ]] || { echo "Expected NiKA revision $commit"; exit 1; }
python3.12 -m venv .venv-sim
.venv-sim/bin/python -m pip install -c simulation/constraints.txt -e "$src" 'kathara==3.8.4' 'docker==7.2.0' 'numpy==2.5.5'
.venv-sim/bin/python -m nika.net_env.utils.kathara.docker_files.docker_images nika/base:0.2.0 nika/frr:0.2.0
