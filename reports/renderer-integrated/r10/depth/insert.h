  /* Private diagnostic only, single full 1920 x 1080 tile. Every stripe
   * has 128 pixels, hence 128 AOV values. Never touch Combined or RNG. */
  if (kernel_data.film.pass_aov_value != PASS_UNUSED) {
    const uint32_t nb_p = INTEGRATOR_STATE(state, path, render_pixel_index);
    const uint32_t nb_d = INTEGRATOR_STATE(state, path, bounce);
    const uint32_t nb_t = INTEGRATOR_STATE(state, path, transparent_bounce);
    const uint32_t nb_flag = INTEGRATOR_STATE(state, path, flag);
    const uint32_t nb_hop = min(nb_d + nb_t, 31u);
    const uint32_t nb_stride = kernel_data.film.pass_stride;
    ccl_global float *nb_out = render_buffer + (nb_p & ~127u) * nb_stride + kernel_data.film.pass_aov_value;
    film_write_pass_float(nb_out + nb_hop * nb_stride, 1.0f);
    film_write_pass_float(nb_out + (32u + min(nb_d, 31u)) * nb_stride, 1.0f);
    if (nb_flag & (PATH_RAY_TERMINATE_ON_NEXT_SURFACE | PATH_RAY_TERMINATE_AFTER_TRANSPARENT)) {
      film_write_pass_float(nb_out + (64u + nb_hop) * nb_stride, 1.0f);
    }
    if (nb_t >= uint32_t(kernel_data.integrator.transparent_max_bounce)) {
      film_write_pass_float(nb_out + 105u * nb_stride, 1.0f);
    }
    if (nb_hop == 0u && (nb_p & 127u) == 0u) {
      film_write_pass_float(nb_out + 96u * nb_stride, float(kernel_data.integrator.max_bounce));
      film_write_pass_float(nb_out + 97u * nb_stride, float(kernel_data.integrator.max_glossy_bounce));
      film_write_pass_float(nb_out + 98u * nb_stride, float(kernel_data.integrator.max_diffuse_bounce));
      film_write_pass_float(nb_out + 99u * nb_stride, float(kernel_data.integrator.max_transmission_bounce));
      film_write_pass_float(nb_out + 100u * nb_stride, float(kernel_data.integrator.max_volume_bounce));
      film_write_pass_float(nb_out + 101u * nb_stride, float(kernel_data.integrator.transparent_max_bounce));
      film_write_pass_float(nb_out + 102u * nb_stride, float(kernel_data.integrator.min_bounce));
      film_write_pass_float(nb_out + 103u * nb_stride, float(kernel_data.integrator.transparent_min_bounce));
      film_write_pass_float(nb_out + 104u * nb_stride, 123.0f);
    }
  }
