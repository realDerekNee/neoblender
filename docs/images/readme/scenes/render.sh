#!/bin/sh
# README gallery and banner renders. Run from the repository root after
#   cargo build --release -p neoblender-cli --bin neoblender
# Each line is one command; the README shows its whole-command wall time on a Mac mini M4 Pro (Metal),
# median of 3 cold runs. Perfume scenes divide every light by 2^10 and render with --exposure 10:
# same image, but it keeps the renderer's fixed indirect clamp from cutting the caustics.
set -e
NB=./target/release/neoblender
S=docs/images/readme/scenes
mkdir -p out/readme
$NB eval $S/perfume.nb      --json --pathtrace out/readme/perfume.png      -W 1600 -H 1000 -s 256 --exposure 10
$NB eval $S/product.nb      --json --pathtrace out/readme/product.png      -W 1600 -H 1000 -s 256
$NB eval $S/interior.nb     --json --pathtrace out/readme/interior.png     -W 1600 -H 1000 -s 64 --exposure 0.8
$NB eval $S/machine.nb      --json --pathtrace out/readme/machine.png      -W 1600 -H 1000 -s 64
$NB eval $S/robot.nb        --json --pathtrace out/readme/robot.png        -W 1600 -H 1000 -s 64 --exposure 0.3
$NB eval $S/arch.nb         --json --pathtrace out/readme/arch.png         -W 1600 -H 1000 -s 64
$NB eval $S/banner-dark.nb  --json --pathtrace out/readme/banner-dark.png  -W 1920 -H 768 -s 256 --exposure 10
$NB eval $S/banner-light.nb --json --pathtrace out/readme/banner-light.png -W 1920 -H 768 -s 256 --exposure 10
