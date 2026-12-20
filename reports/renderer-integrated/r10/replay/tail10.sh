# Each group of independent checks is admitted only within the same bounded lease.
function room_for {
    (( $(slot_age) + $1 < 341 && $(date +%s) < INTEGRATED_STOP_AT - $1 - 10 ))
}
function tests_safe {
    if grep -Ei 'kIOGPU|GPU Hang|Metal command buffer error|Metal retry|GPU reset|GPU timeout|expired GPU slot' "$o/batch-$1.log" >/dev/null;then return 1;fi
}
tests_safe "$1" || exit 76
if room_for 58 && [[ ! -e "$o/post-r6/metal-product" ]];then
    "$py" .integrate/r6gate10.py metal >"$o/post-r6/metal.log" 2>&1 || echo 'R6 validation incomplete'
fi
if room_for 35 && [[ ! -e "$o/physics/metal-reference.csv" && ! -d "$o/physics/metal-reference" ]];then
    "$py" "$here/physical.py" r10 metal-reference || echo 'Check reference gate evidence'
fi
if room_for 57 && [[ ! -e "$o/physics/motion.csv" && ! -d "$o/physics/motion" ]];then
    "$py" "$here/physical.py" r10 motion || echo 'Check motion gate evidence'
fi
if room_for 154 && [[ ! -f "$o/six-metal.log" && -s "$o/test-ready" ]];then
    shasum -a256 -c "$o/test-ready" >"$o/test-hash-status.log"
    "$py" .integrate/checks10.py "$1" || echo 'inspect checks'
fi
if (( $(slot_age)<280 && $(date +%s) < INTEGRATED_STOP_AT - 113 )) && [[ -e "$o/six-metal.log" && ! -e "$o/metal-correctness.log" ]]; then
    "$py" .integrate/verify10.py >"$o/extra-verify.log" 2>&1 || echo 'inspect extra checks'
fi
if [[ "$1" == classroom-contrast && -s "$o/post-reference.log" && -f "$o/six-metal.log" && -f "$o/early/probe.sha256" && ! -f "$o/early/baseline.log" ]] && room_for 81;then
    tests_safe "$1" || exit 76
    "$py" .integrate/early10.py
fi
if room_for 60 && [[ -s "$o/six-metal.log" && ! -e "$o/anim/no-history.log" ]];then
    "$py" .integrate/anim10.py || echo 'check animation logs'
fi
