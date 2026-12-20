shasum -a256 -c "$o/probes.sha256"
if [[ "$1" == perfume-parts ]];then
    "$py" .integrate/reference_parts10.py perfume_glass
    set -- perfume_glass
fi
if [[ "$1" == perfume-final || "$1" == phone_dark || "$1" == speaker_light ]];then
    if [[ "$1" == perfume-final ]];then set -- perfume_glass;fi
    "$py" .integrate/timing_first10.py "$1" capture
    "$py" .integrate/reference_parts10.py "$1"
    "$py" .integrate/timing_first10.py "$1" pair
fi
case "$1" in
    perfume_glass|phone_dark|speaker_light)
        "$py" .integrate/product10.py "$1"
        if [[ "$1" == perfume_glass ]] && (( $(slot_age) < 355 ));then
            OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" "$o/perfume/highlights.py" >"$o/perfume/comparison.log" 2>&1 || echo 'inspect panels'
        fi ;;
    water)
        "$py" .integrate/water10.py
        "$py" "$here/stills.py" r10 water-cycles water
        "$py" "$here/energy.py" r10 water ;;
    volume)
        INTEGRATED_VOLUME_PARTS=1 "$py" "$here/volume.py" r10 reference
        "$py" "$here/volume.py" r10 native reference score
        "$py" "$here/energy.py" r10 volume ;;
    film|film-next*) "$py" .integrate/film10.py r10 ;;
    film-refs) "$py" "$here/phone.py" r10 refs ;;
    physics*)
        if [[ ! -s "$o/post-r6/metal-physics-needle.csv" ]];then "$py" .integrate/r6gate10.py metal >"$o/post-r6/metal.log" 2>&1;fi
        if [[ ! -s "$o/physics/metal-reference.csv" ]]; then "$py" "$here/physical.py" r10 metal-reference;fi
        if [[ ! -s "$o/physics/motion.csv" ]];then "$py" "$here/physical.py" r10 motion;fi ;;
    *) exit 2 ;;
esac
