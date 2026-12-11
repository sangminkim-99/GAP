#!/usr/bin/env bash
# Pull result artifacts only. Never transfers home-directory configuration/secrets.
set -euo pipefail
cd "$(dirname "$0")/.."
rsync -az dirac.3dv.kr:robotics/GAP/results/ results/
for task in can square; do
  mkdir -p "configs/$task"
  rsync -az "dirac.3dv.kr:robotics/GAP/configs/$task/${task}_*.json" "configs/$task/"
done
mkdir -p configs/official500
rsync -az 'dirac.3dv.kr:robotics/GAP/configs/official500/*.yaml' configs/official500/
