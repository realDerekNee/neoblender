# Non-timed post-R6 checks only after the requested scene is complete.
if (( $(slot_age) < 262 && $(date +%s) < INTEGRATED_STOP_AT - 110 ));then
    if [[ ! -e "$o/post-r6/metal-physics-needle.csv" && ! -e "$o/post-r6/metal-product" ]];then
        "$py" .integrate/r6gate9.py metal >"$o/post-r6/metal.log" 2>&1
    fi
    if [[ ! -e "$o/physics/metal-reference.csv" && ! -d "$o/physics/metal-reference" ]];then
        "$py" "$here/physical.py" r9 metal-reference
    fi
fi
if (( $(slot_age) < 264 && $(date +%s) < INTEGRATED_STOP_AT - 65 )) && [[ ! -e "$o/physics/motion.csv" && ! -d "$o/physics/motion" ]];then
    "$py" "$here/physical.py" r9 motion
fi
# Remaining regression work at the end of a complete scene ticket, no second lease.
if (( $(slot_age) < 229 && $(date +%s) < INTEGRATED_STOP_AT - 202 )) && [[ ! -e "$o/metal-correctness.log" ]]; then
    "$py" .integrate/verify9.py >"$o/extra-verify.log" 2>&1 || echo 'Review extra-verify'
fi
if (( $(slot_age) < 300 && $(date +%s) < INTEGRATED_STOP_AT - 60 )) && [[ ! -e "$o/anim/no-history.log" ]];then
    "$py" .integrate/anim9.py
fi
