//! Same opaque triangles and primary/limited shadow rays, without shading or denoising.
//! Compare CPU full-precision BVH with Metal hardware queries, including submission time.
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Requires Metal RT");
}
#[cfg(target_os = "macos")]
fn main() {
    use neoblender_render::{bvh::flatten_scene_tris, Bvh};
    use objc2::rc::Retained;
    use objc2_foundation::{NSArray, NSString};
    use objc2_metal::*;
    use rayon::prelude::*;
    use std::{ptr::NonNull, time::Instant};

    let mut scene = neoblender_dsl::SceneSession::new();
    scene
        .eval_script(
            &std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap(),
            true,
        )
        .unwrap();
    let frame = neoblender_kernel::evaluate_frame(&scene.scene, 0.);
    let (tris, ..) = flatten_scene_tris(&scene.scene, &frame);
    let n = tris.len();
    let dev = MTLCreateSystemDefaultDevice().unwrap();
    assert!(dev.supportsRaytracing());
    let queue = dev.newCommandQueue().unwrap();
    let lib = dev
        .newLibraryWithSource_options_error(
            &NSString::from_str(
                r#"
        #include <metal_stdlib>
        #include <metal_raytracing>
        using namespace metal;
        using namespace raytracing;
        kernel void query(primitive_acceleration_structure accel [[buffer(0)]],
                          device const float4 *o [[buffer(1)]], device float *t [[buffer(2)]],
                          constant uint &shadow [[buffer(3)]], uint i [[thread_position_in_grid]]) {
            intersector<triangle_data> it;
            it.assume_geometry_type(geometry_type::triangle);
            it.accept_any_intersection(shadow!=0);
            auto h=it.intersect(ray(o[i].xyz,float3(0,0,-1),1.e-5f,shadow==2u?3.14f:(shadow?3.15f:8.f)),accel);
            t[i]=h.type==intersection_type::none ? -1.f : (shadow?1.f:h.distance);
        }
    "#,
            ),
            None,
        )
        .expect("compile comparison");
    let func = lib.newFunctionWithName(&NSString::from_str("query")).unwrap();
    let pso = dev.newComputePipelineStateWithFunction_error(&func).unwrap();
    let start = Instant::now();
    let mut verts = Vec::with_capacity(3 * n);
    for t in &tris {
        verts.push(t.v0);
        for edge in [&t.e1, &t.e2] {
            verts.push(std::array::from_fn(|i| t.v0[i] + edge[i]));
        }
    }
    let upload = |data: &[f32]| unsafe {
        // MTL copies the complete slice before returning. Both sources are nonempty f32 arrays.
        dev.newBufferWithBytes_length_options(
            NonNull::new(data.as_ptr().cast_mut().cast()).unwrap(),
            std::mem::size_of_val(data),
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap()
    };
    let vb = upload(verts.as_flattened());
    let geo = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
    geo.setVertexBuffer(Some(&vb));
    geo.setVertexStride(12);
    geo.setTriangleCount(n);
    geo.setOpaque(true);
    let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    let gd: Retained<MTLAccelerationStructureGeometryDescriptor> = Retained::into_super(geo);
    desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[gd])));
    let sizes = dev.accelerationStructureSizesWithDescriptor(&desc);
    let accel = dev
        .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
        .unwrap();
    let scratch = dev
        .newBufferWithLength_options(
            sizes.buildScratchBufferSize.max(16),
            MTLResourceOptions::StorageModePrivate,
        )
        .unwrap();
    let cb = queue.commandBuffer().unwrap();
    let ae = cb.accelerationStructureCommandEncoder().unwrap();
    ae.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&accel, &desc, &scratch, 0);
    ae.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    assert!(cb.status() == MTLCommandBufferStatus::Completed);
    let metal_build = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    let b = Bvh::build_core(tris);
    let cpu_build = start.elapsed().as_secs_f64() * 1e3;
    let rays: Vec<[f32; 4]> = (0..1024 * 512)
        .map(|i| {
            let x = ((i % 1024) as f32 + 0.473) * 16. / 1024. - 8.;
            let y = ((i / 1024) as f32 + 0.275) * 8. / 512. - 4.;
            [x, y, 3.6, 0.]
        })
        .collect();
    let nr = rays.len();
    let origins = upload(rays.as_flattened());
    let out = dev
        .newBufferWithLength_options(nr * 4, MTLResourceOptions::StorageModeShared)
        .unwrap();
    // A section of the gallery is exactly 3.15 units from the origin.
    // Keep that adversarial endpoint as a separate probe.
    let mut nearest = vec![];
    for shadow in [0u32, 1u32, 2u32] {
        let limit = [800., 315., 314.][shadow as usize] / 100.;
        let mut near_end = 0;
        let mut cpu_only = 0;
        let mut max_delta = 0f32;
        let mut cpu_ms = vec![];
        let mut metal_ms = vec![];
        let mut misses = 0;
        let mut max_error = 0f32;
        for k in 0..6 {
            let mut expected = vec![0.; nr];
            let t = Instant::now();
            expected.par_iter_mut().zip(&rays).for_each(|(px, &[x, y, z, _])| {
                let o = [x, y, z];
                let d = [0., 0., -1.];
                *px = if shadow == 0 {
                    b.intersect(o, d, 1e-5, 8.).map_or(-1., |v| v.t)
                } else if b.occluded(o, d, 1e-5, limit) {
                    1.
                } else {
                    -1.
                };
            });
            let cpu = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let cb = queue.commandBuffer().unwrap();
            let enc = cb.computeCommandEncoder().unwrap();
            enc.setComputePipelineState(&pso);
            // Inputs and output have exactly nr elements, with one writer per dispatch index.
            unsafe {
                enc.setAccelerationStructure_atBufferIndex(Some(&accel), 0);
                enc.setBuffer_offset_atIndex(Some(&origins), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&out), 0, 2);
                enc.setBytes_length_atIndex(NonNull::from(&shadow).cast(), 4, 3);
            }
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: nr,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.status() == MTLCommandBufferStatus::Completed);
            let gpu = t.elapsed().as_secs_f64() * 1e3;
            if k > 0 {
                cpu_ms.push(cpu);
                metal_ms.push(gpu);
            }
            // Read shared memory only after completion. Drop the view before the next dispatch.
            let actual = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<f32>(), nr) };
            misses = 0;
            if shadow == 0 {
                nearest.clone_from(&expected);
            }
            near_end = 0;
            cpu_only = 0;
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert!(a.is_finite());
                if (a < 0.) != (b < 0.) {
                    misses += 1;
                    let delta = (nearest[i] - limit).abs();
                    max_delta = max_delta.max(delta);
                    near_end += usize::from(delta <= 1e-5);
                    cpu_only += usize::from(a < 0.);
                } else {
                    max_error = max_error.max((a - b).abs());
                }
            }
        }
        assert_eq!(misses, near_end, "hit mask disagreement away from endpoint");
        assert!(max_error <= 1e-5, "unexpected hit distance difference: {max_error}");
        println!(
            "{}",
            serde_json::json!({"tris":n,"rays":nr,"shadow":shadow!=0,"cpu_ms":cpu_ms,"metal_ms":metal_ms,"cpu_build_ms":cpu_build,"metal_build_ms":metal_build,"limit":limit,"near_end":near_end,"max_endpoint_delta":max_delta,"cpu_only":cpu_only,"mask_disagreement":misses,"max_depth_error":max_error})
        );
    }
}
