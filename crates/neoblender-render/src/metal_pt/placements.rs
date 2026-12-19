//! Additional static placements for the fixed-sample layer pipeline. The
//! source mesh stays in the normal scene. Only its repeated placements go
//! into the TLAS, indexed by the same triangle IDs as the shading buffers.
//! Uses the BLAS/TLAS encoder ordering from the huge-scenes renderer.
use super::*;
type Accel = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;

pub(super) struct Placements {
    top: Accel,
    bottom: Vec<Accel>,
}

impl Placements {
    pub(super) fn build(
        g: &Gpu,
        plan: &crate::lightmix::GroupPlan,
        tris: &[crate::bvh::PackedTri],
    ) -> Result<Self, String> {
        let dev = &*g.dev;
        let cb = g.queue.commandBuffer().ok_or("instance command buffer")?;
        let encoder = cb
            .accelerationStructureCommandEncoder()
            .ok_or("instance BLAS encoder")?;
        let build = |enc: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>,
                     desc: &MTLAccelerationStructureDescriptor|
         -> Result<Accel, String> {
            let sizes = dev.accelerationStructureSizesWithDescriptor(desc);
            let accel = dev
                .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
                .ok_or("instance AS storage")?;
            let scratch = dev
                .newBufferWithLength_options(
                    sizes.buildScratchBufferSize.max(16),
                    MTLResourceOptions::StorageModePrivate,
                )
                .ok_or("instance scratch")?;
            enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&accel, desc, &scratch, 0);
            Ok(accel)
        };
        let mut bottom = Vec::new();
        for &[start, end] in &plan.instance_ranges {
            let mut verts = Vec::<[f32; 3]>::with_capacity(3 * (end - start) as usize);
            for tri in &tris[start as usize..end as usize] {
                verts.push(tri.v0);
                for e in [tri.e1, tri.e2] {
                    verts.push(std::array::from_fn(|k| tri.v0[k] + e[k]));
                }
            }
            let vb = buf_with(dev, &verts).ok_or("instance vertices")?;
            let geometry = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
            geometry.setVertexBuffer(Some(&vb));
            geometry.setVertexStride(12);
            geometry.setTriangleCount(verts.len() / 3);
            geometry.setOpaque(true);
            let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
            let item: Retained<MTLAccelerationStructureGeometryDescriptor> = Retained::into_super(geometry);
            desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[item])));
            bottom.push(build(&encoder, &desc)?);
        }
        encoder.endEncoding();
        let start = plan.film_rows[0][2] as usize;
        let records = plan.film_rows[start..]
            .chunks_exact(4)
            .map(|rows| {
                let columns = std::array::from_fn(|i| MTLPackedFloat3 {
                    x: rows[1][i],
                    y: rows[2][i],
                    z: rows[3][i],
                });
                MTLAccelerationStructureInstanceDescriptor {
                    transformationMatrix: MTLPackedFloat4x3 { columns },
                    mask: rows[0][2] as u32,
                    intersectionFunctionTableOffset: 0,
                    options: MTLAccelerationStructureInstanceOptions::Opaque
                        | MTLAccelerationStructureInstanceOptions::DisableTriangleCulling,
                    accelerationStructureIndex: rows[0][1] as u32,
                }
            })
            .collect::<Vec<_>>();
        let stream = buf_with(dev, &records).ok_or("TLAS stream")?;
        let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
        desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(&bottom)));
        desc.setInstanceDescriptorBuffer(Some(&stream));
        desc.setInstanceCount(records.len());
        desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
        let second = cb
            .accelerationStructureCommandEncoder()
            .ok_or("instance TLAS encoder")?;
        let top = build(&second, &desc)?;
        second.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if cb.status() != MTLCommandBufferStatus::Completed {
            return Err(format!("instance acceleration structure build: {:?}", cb.error()));
        }
        Ok(Self { top, bottom })
    }
    pub(super) fn bind(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        // Slot 29 is otherwise used only by adaptive sampling, which is
        // always disabled when the layer film is active.
        unsafe {
            enc.setAccelerationStructure_atBufferIndex(Some(&self.top), 29);
        }
        for b in &self.bottom {
            enc.useResource_usage(ProtocolObject::from_ref(&**b), MTLResourceUsage::Read);
        }
    }
}
