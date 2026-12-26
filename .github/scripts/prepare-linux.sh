#!/usr/bin/env bash
# A slow Ubuntu mirror should not serialize the Rust build behind FFmpeg.
# This step only prepares tests. Both prerequisites must pass before running any.
set -euo pipefail

has_encoders() {
    ffprobe -version >/dev/null 2>&1 &&
        ffmpeg -hide_banner -encoders 2>/dev/null | awk '
            $2 == "libx264"    { yuv = 1 }
            $2 == "libx264rgb" { rgb = 1 }
            END { exit !(yuv && rgb) }
        '
}

install_encoder() {
    sudo apt-get -o Acquire::Retries=2 update
    sudo apt-get -o Acquire::Retries=2 install -y --no-install-recommends ffmpeg
    if ! has_encoders; then
        echo '::error::FFmpeg needs libx264, libx264rgb and ffprobe'
        return 1
    fi
    echo "FFmpeg ready after ${SECONDS}s"
}

if has_encoders; then
    echo 'FFmpeg and both required encoders are already available'
    exit 0
fi

install_encoder &
encoder_pid=$!
build_status=0
cargo test --locked --release --workspace --exclude neoblender-bridge --no-run || build_status=$?
encoder_status=0
wait "$encoder_pid" || encoder_status=$?
if (( build_status || encoder_status )); then
    echo "::error::Linux preparation failed (test build $build_status, FFmpeg $encoder_status)"
    exit 1
fi
