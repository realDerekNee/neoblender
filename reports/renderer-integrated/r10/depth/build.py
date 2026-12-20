from pathlib import Path
import hashlib
q=Path(__file__).resolve().parent
src=Path('/Applications/Blender.app/Contents/Resources/5.3/scripts/addons_core/cycles/source')
dst=Path('.integrate/cycles10/source')
f='kernel/integrator/intersect_closest.h'
s=(src/f).read_text()
mark='  PROFILING_INIT(kg, PROFILING_INTERSECT_CLOSEST);'
assert s.count(mark)==1 and (dst/f).resolve()!= (src/f).resolve()
# Count actual stochastic exits, independently of terminal flags.
assert s.count('integrator_intersect_terminate(kg, state, flags)')==2
s=s.replace('const int shader_flags)\n{','const int shader_flags, ccl_global float *nb_render)\n{',1)
s=s.replace('integrator_intersect_terminate(kg, state, flags)','integrator_intersect_terminate(kg, state, flags, render_buffer)')
rr='if (continuation_probability == 0.0f || terminate >= continuation_probability) {'
assert s.count(rr)==1
s=s.replace(rr,rr+"""
      if (kernel_data.film.pass_aov_value != PASS_UNUSED) {
        const uint32_t nb_pix = INTEGRATOR_STATE(state, path, render_pixel_index);
        const uint32_t nb_idx = min(uint32_t(INTEGRATOR_STATE(state, path, bounce) +
            INTEGRATOR_STATE(state, path, transparent_bounce)), 19u);
        film_write_pass_float(nb_render + ((nb_pix & ~127u) + 106u + nb_idx) *
            kernel_data.film.pass_stride + kernel_data.film.pass_aov_value, 1.0f);
      }""")
(dst/f).write_text(s.replace(mark,mark+'\n'+(q/'insert.h').read_text()))
with (q/'source.sha256').open('w') as h:
    for p in [src/f,dst/f,src/'kernel/integrator/path_state.h',src/'kernel/film/write.h']:
        print(hashlib.sha256(p.read_bytes()).hexdigest(),p,file=h,sep="  ")
