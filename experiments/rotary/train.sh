#!/usr/bin/env bash
# Run from the project root in an activated Lab environment.
set -euo pipefail
D=experiments/rotary
R=${1:-runs/rotary}
mkdir -p "$R"
python "$D/bench.py" --count 512 --out "$R/contact"
python "$D/policy.py" --count 2048 --updates 401 --randomize --seed 1207 --out "$R/ppo" | tee "$R/ppo.log"

radii=(.022 .0195 .024)
for j in 0 1 2; do
  python "$D/collect.py" --lens warp --pixels 96 --count 64 --frames 72 --style "$j" \
    --seed "$((301+j))" --radius "${radii[j]}" --out "$R/img$j"
done
python "$D/vision.py" "$R"/img{0,1,2}/views.pt --out "$R/reader.pt" | tee "$R/reader.log"
python "$D/export.py" "$R/ppo/actor-401.pt" "$R/reader.pt" "$R/weights.npz"

x=(7 -5 2 -8 6 -1)
y=(-3 -6 8 2 5 -7)
for j in 0 1 2 3 4 5; do
  style=$((j%3))
  python "$D/collect.py" --count 64 --frames 20 --out "$R/loc$j" --lens warp --pixels 96 \
    --style "$style" --radius "${radii[style]}" --seed "$((990+j))" --offset-mm "${x[j]}" "${y[j]}"
done
python "$D/locate.py" --data "$R" --out "$R/locator.npz" --epochs 40 | tee "$R/location.log"
python "$D/locate.py" --data "$R" --out "$R/locator-wide.npz" --epochs 65 --wide | tee "$R/wide.log"
