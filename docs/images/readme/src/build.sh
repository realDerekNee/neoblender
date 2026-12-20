#!/bin/sh
# Re-make every README figure and number from results.json.
#   docs/images/readme/src/build.sh [lane outputs root] [fonts dir] [film frames dir]
# Needs Python 3 with Pillow (WebP). Fonts: Inter 4.1 (extras/ttf) + NotoSansSC.ttf (both OFL), not in the repo.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
img="$(dirname "$here")"
repo="$(cd "$img/../../.." && pwd)"
root="${1:-$HOME/Documents/flowith/neoblender-renderer}"
fonts="${2:-$HOME/Documents/flowith/.worktrees/.readme-tools2/dl}"
film="${3:-$root/round1/film2/neoblender_lineup_v13_1080p_frames}"
py="${PYTHON:-python3}"
# every figure below is re-made; drop the old ones so a figure whose numbers are gone cannot linger
rm -f "$img"/hero-*.webp "$img"/hero-*.jpg "$img"/scoreboard-*.svg "$img"/firstframe-*.svg \
      "$img"/compare-*.jpg "$img"/records-*.jpg "$img"/film-*.webp
"$py" "$here/make_scoreboard.py" "$img/results.json" "$img"
"$py" "$here/make_compare.py" "$img/results.json" "$root" "$fonts" "$img"
"$py" "$here/make_hero.py" "$img/results.json" "$film" "$fonts" "$img" --fps 15 --seconds 6
"$py" "$here/fill_readme.py" "$img/results.json" "$repo"
