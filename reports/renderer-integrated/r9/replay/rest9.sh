shasum -a256 -c "$o/probes.sha256"
case "$1" in
    perfume_glass) "$py" .integrate/perfume9.py ;;
    phone_dark|speaker_light)
        "$py" "$here/stills.py" r9 "$1"
        "$py" "$here/energy.py" r9 "$1" ;;
    water)
        "$py" .integrate/water9.py
        "$py" "$here/stills.py" r9 water-cycles water
        "$py" "$here/energy.py" r9 water ;;
    volume)
        INTEGRATED_VOLUME_PARTS=1 "$py" "$here/volume.py" r9 reference
        "$py" "$here/volume.py" r9 native reference
        "$py" "$here/energy.py" r9 volume ;;
    film)
        "$py" "$here/phone.py" r9 movie
        PYTHONPATH="$here" "$py" -c 'from phone import cycles; cycles("r256",[90])' r9
        "$py" "$here/film_parts.py" r9 0 ;;
    film-1|film-2|film-3) "$py" "$here/film_parts.py" r9 "${1#film-}" ;;
    film-join) "$py" "$here/film_parts.py" r9 join ;;
    film-refs) "$py" "$here/phone.py" r9 refs ;;
    physics*)
        if [[ ! -s "$o/post-r6/metal-physics-needle.csv" ]];then "$py" .integrate/r6gate9.py metal >"$o/post-r6/metal.log" 2>&1;fi
        if [[ ! -s "$o/physics/metal-reference.csv" ]]; then "$py" "$here/physical.py" r9 metal-reference;fi
        if [[ ! -s "$o/physics/motion.csv" ]];then "$py" "$here/physical.py" r9 motion;fi ;;
    *) exit 2 ;;
esac
