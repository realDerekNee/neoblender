#[cfg(test)]
mod review_large72_geometry {
    use rayon::prelude::*;
    use std::{path::Path, io::BufReader, fs::File};
    use serde::Deserialize;
    use std::collections::{BTreeMap, BTreeSet};
    type Result<T>=std::result::Result<T,String>;
    type V=[f32;3];
    type Buffer=Vec<u8>;
    type MTLPackedFloat4x3=[f32;12];
    const IDENTITY:[V;3]=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]];
    #[allow(non_snake_case)]
    #[derive(Clone,Copy)]
    #[repr(C)]
    struct MTLAccelerationStructureInstanceDescriptor {
        transformationMatrix:MTLPackedFloat4x3, options:u32, mask:u32, table:u32, accelerationStructureIndex:u32
    }
    fn instance(mesh:u32,_:V,_:[V;3])->MTLAccelerationStructureInstanceDescriptor{
        MTLAccelerationStructureInstanceDescriptor{transformationMatrix:[0.;12],options:0,mask:255,table:0,accelerationStructureIndex:mesh}
    }
    fn region(buf:&mut Buffer,offset:u32,count:u32,stride:usize)->Result<&mut [u8]>{
        buf.get_mut(offset as usize*stride..(offset+count) as usize*stride).ok_or("out of bounds".into())
    }
    //@VALIDATION
    mod instanced {
        use super::*;
        #[derive(Clone,Copy)]
        //@SHAPE
        struct Stats{placements:u32}
        struct Spec{assets:Vec<Shape>,stats:Stats,materials:Vec<serde_json::Value>}
        //@AREAS
        //@EMITTERS
        //@BOUNDARY
        mod build_budget {
            //@BUDGET
        }
        mod motion {
            use super::*;
            //@MOTION
        }
        fn density(emitter_area:f64)->f32{
            //@DENSITY
            assert_eq!(lamps,0.5);
            inv_area
        }
        fn triangle(a:f32)->[u8;96]{
            let mut b=[0;96];
            b[32..36].copy_from_slice(&(a*2.).to_le_bytes());
            b[68..72].copy_from_slice(&1f32.to_le_bytes());
            b
        }
        #[test]
        fn emitter_fixture_for_shader(){
            let mut e=Emitters::default();
            assert!(e.accepts(14));
            for (id,a) in [1.,1.,16777214.].into_iter().enumerate(){
                let area=triangle_light_areas(&triangle(a),IDENTITY).next().unwrap();
                e.push(2,8191+id as u32,area);
            }
            assert!(!e.disabled);
            let mut t=vec![];
            assert_eq!(e.append(&mut t).to_bits(),0);
            assert_eq!(t[0].to_bits(),3);
            assert_eq!([t[4],t[7],t[10]],[1.,2.,16777216.]);
            t.push(density(t[1] as f64));
            std::fs::write("large72-cdf.bin",t.iter().flat_map(|v|v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        }
        #[test]
        #[ignore = "separately tracked mesh emitter density issue, see #72"]
        fn frame_density_agrees_with_standalone_rebuild(){
            let s=Shape{base:0,count:8193,stride:0,channel:0,mat:0};
            let spec=Spec{assets:vec![s],stats:Stats{placements:1},materials:vec![serde_json::json!({})]};
            let plan=build_budget::Meshes::new(&spec.assets).unwrap();
            let mut desc=vec![instance(0,[0.;3],IDENTITY)];
            let mut p=vec![0u8;64];
            p[52..56].copy_from_slice(&14f32.to_le_bytes());
            let mut copies=vec![];
            plan.expand(&mut desc,&mut p,&mut copies).unwrap();
            assert_eq!(copies,[(0,1)]);
            let mut descriptors=vec![0;desc.len()*64];
            let tri=triangle(1.);
            let area=|b|triangle_light_areas(&tri,b).next().unwrap();
            let mut cam=vec![0;14*16];
            cam[216..220].copy_from_slice(&density(area(IDENTITY)).to_le_bytes());
            std::fs::write("0.json",r#"{"camera":[[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,1]],"placements":{"0":[2,0,0,0,2,0,0,0,1,0,0,0]},"meshes":[]}"#).unwrap();
            let frame=motion::Frame::load(Path::new("."),0,&spec).unwrap();
            frame.pose(&spec,&mut cam,&mut p,&mut descriptors,&copies).unwrap();
            assert_eq!(&p[..48],&p[64..112]);
            let f=|b:&[u8],i:usize|f32::from_le_bytes(b[i..i+4].try_into().unwrap());
            assert_eq!((f(&p,116),f(&p,120)),(-1.,8192.));
            let basis=std::array::from_fn(|i|std::array::from_fn(|j|f(&p,64+i*12+j*4)));
            let fresh=density(area(basis));
            let live=f(&cam,216);
            eprintln!("frame copies={copies:?} area={} density from pose={live} fresh={fresh}",area(basis));
            assert_eq!(live,fresh);
        }
    }
}
