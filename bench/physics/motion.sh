#!/bin/sh
set -eu
for n in "$@"; do
    d=".audit/motion/$n"
    mkdir -p "$d"
    binary="$n"
    spec=16,queue1
    if [ "$n" = radius0 ]; then binary=video-10x; spec=0,queue1; fi
    PHYS_SPEC="$spec" NB_VIDEO_DENOISE=temporal NB_VIDEO_RGB=1 NB_ANIM_TRANSPORT_TIMINGS=1 NB_ANIM_TRANSPORT_RIGID=1 \
    sh bench/physics/lock.sh ".audit/$binary-motion" .audit/motion.json "$d" >"$d/log" 2>&1
    if [ "$n" = video-denoise ]; then
        ffmpeg -y -loglevel error -i "$d/candidate.mp4" -pix_fmt rgba -f rawvideo "$d/candidate.rgba"
    fi
    wc -c "$d"/*.rgba
    sleep 2
done
