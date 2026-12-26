#!/bin/bash
set -euo pipefail
clang++ --version
echo | clang++ -std=c++20 -dM -E -x c++ -include cmath - | grep -E 'GLIBCXX_RELEASE|__GLIBCXX__|_LIBCPP_VERSION' || :
python3 lamps72/check.py
cp lamps72/actual.cpp /tmp/orig-selector.cpp
for path in std builtin; do
    if [[ $path == builtin ]]; then
        sed 's/using std::fma;/#define fma __builtin_fmaf/' /tmp/orig-selector.cpp > lamps72/actual.cpp
    fi
    for option in -fno-fast-math -ffast-math; do
        echo "=== $path $option"
        clang++ -std=c++20 -O2 "$option" -S -emit-llvm fp72/probe.cpp -o /tmp/probe.ll
        sed -n '/^define .*@scalar_next(/,/^}/p; /^define .*@scalar_residual(/,/^}/p;' /tmp/probe.ll
        sed -n '/^define .*@_Z4draw/,/^}/p' /tmp/probe.ll | grep -E 'fma\.|fmul |fadd |fsub |fcmp ' | tail -40
        clang++ -std=c++20 -O2 "$option" fp72/probe.cpp -o /tmp/probe
        /tmp/probe
        clang++ -std=c++20 -O2 "$option" prefix72/edges.cpp -o /tmp/edges
        if /tmp/edges; then echo 'edge status 0'; else echo "edge status $?"; fi
    done
done
