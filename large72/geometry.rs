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
        use serde_json::{json,Value};
        use std::io::Read;
        #[derive(Clone,Copy)]
        //@SHAPE
        struct Stats{placements:u32,corners:u32}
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
        //@PROGRAM
        //@ELIGIBLE
        fn triangle(a:f32)->[u8;96]{
            let mut b=[0;96];
            b[32..36].copy_from_slice(&(a*2.).to_le_bytes());
            b[68..72].copy_from_slice(&1f32.to_le_bytes());
            b
        }
        fn record(mesh:u32,mask:u32)->Vec<u8>{
            [1f32,0.,0.,0.,1.,0.,0.,0.,1.,0.,0.,0.,mesh as f32,mask as f32,0.3125,0.]
                .into_iter().flat_map(|x|x.to_le_bytes()).collect()
        }
        fn material(transparent:bool)->Value{
            let mut leaves=vec![json!([7,0,vec![0;28]])];
            if transparent {leaves.push(json!([6,0,vec![0;28]]));}
            json!({"channels":[],"node_transparent":transparent,
                   "node_graph":{"leaves":leaves,"ops":[["constant",0,[],[[1,1,1,1]]]]}})
        }
        fn read(b:&[u8],i:usize)->f32{f32::from_le_bytes(b[i..i+4].try_into().unwrap())}
        fn buf_with(_:(),x:&[f32])->Option<Vec<f32>>{Some(x.to_vec())}
        #[test]
        fn frame_density_agrees_with_standalone_rebuild()->Result<()>{
            // Only the last triangle emits. A second asset aliases precisely
            // those corners, so patching the non-light asset changes the lamp.
            let s=Shape{base:0,count:8193,stride:0,channel:0,mat:0};
            let alias=Shape{base:8192*3,count:1,mat:1,..s};
            let c=Stats{placements:1,corners:s.count*3};
            let spec=Spec{assets:vec![s,alias],stats:Stats{placements:c.placements,corners:c.corners},
                          materials:vec![material(false),json!({"channels":[]})]};
            let mut corners=vec![0u8;c.corners as usize*32];
            corners[8192*96..].copy_from_slice(&triangle(1.));
            let mut channels=vec![];
            let mut shading=vec![2.,4.,8.,16.,32.];
            let prefix=shading.clone();
            let mut placements=record(0,14);
            let data=&mut placements[..];
            let non_tree_clamp=true;
            let draw_mesh=true;
            let d=();
            let mut area_lights=motion::AreaLights::new(draw_mesh,shading.len());
            let can_draw:Vec<_>=spec.materials.iter().map(emitter_program).collect();
            let mut descriptors=Vec::new();
            //@STATIC
            assert_eq!((lamp_share,inv_area,mesh_table.to_bits()),(0.5,0.5,5));
            let meshes=build_budget::Meshes::new(&spec.assets)?;
            let mut copies=vec![];
            meshes.expand(&mut descriptors,&mut placements,&mut copies)?;
            assert_eq!(copies,[(0,1)]);
            let mut instances=vec![0;descriptors.len()*64];
            let mut cam=vec![0;14*16];
            cam[208..212].copy_from_slice(&0.3125f32.to_le_bytes());
            motion::AreaLights::write_camera(&mut cam,[lamp_share,inv_area,mesh_table])?;
            let mut tables=shading.clone();
            let dir=std::env::temp_dir().join(format!("review-lights-{}",std::process::id()));
            std::fs::create_dir(&dir).unwrap();
            let path=dir.as_path();
            // Independent physical expectations, including a zero-area
            // interlude, simultaneous edits and an unchanged final frame.
            let frames:[(Option<f32>,Option<f32>,f32);8]=[
                (Some(2.),None,4.),(None,Some(3.),12.),(Some(1.),Some(2.),2.),
                (None,Some(0.),0.),(Some(3.),None,0.),(None,Some(1.),9.),
                (Some(1.),None,1.),(None,None,1.)];
            for (step,(scale,patch,area)) in frames.into_iter().enumerate(){
                let i=step as u32;
                let poses=scale.map_or_else(||json!({}),|x|json!({"0":[x,0,0,0,x,0,0,0,1,0,0,0]}));
                let edits=if let Some(a)=patch{
                    std::fs::write(path.join(format!("{step}-1.bin")),triangle(a)).unwrap();
                    vec![1]
                }else{vec![]};
                let data=json!({"camera":[[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,1]],"placements":poses,"meshes":edits});
                std::fs::write(path.join(format!("{step}.json")),data.to_string()).unwrap();
                //@POSE
                if patch.is_some(){assert_eq!(changed,[0,1]);}
                assert_eq!(area_lights.touched(&frame),step!=7);
                //@REFRESH
                assert_eq!(&placements[..48],&placements[64..112]);
                assert_eq!((read(&placements,116),read(&placements,120)),(-1.,8192.));
                assert_eq!((read(&cam,208),read(&cam,220).to_bits()),(0.3125,5));
                assert_eq!(&tables[..5],prefix);
                let density=if area==0.{0.}else{0.5/area};
                assert_eq!(read(&cam,212),if area==0.{1.}else{0.5});
                assert_eq!(read(&cam,216),density);
                let t=&tables[5..];
                if area==0.{assert_eq!(t,[0.,0.]);}else{
                    assert_eq!(t.len(),5);
                    assert_eq!((t[0].to_bits(),t[1],t[2].to_bits(),t[3].to_bits(),t[4]),(1,0.5,0,8192,0.5));
                }
                let mut fresh=motion::AreaLights::new(true,prefix.len());
                fresh.push(0,false);
                let mut fresh_t=prefix.clone();
                let weights=fresh.rebuild(&spec.assets,&can_draw,&placements[..64],&corners,&mut fresh_t)?;
                assert_eq!(weights.map(f32::to_bits),[read(&cam,212),density,read(&cam,220)].map(f32::to_bits));
                assert_eq!(tables,fresh_t);
                eprintln!("frame {step} area={area} density={} table={} fresh=exact",read(&cam,216),t[0].to_bits());
            }
            Ok(())
        }

        #[test]
        fn emitter_fixture_for_shader(){
            let mut bytes=Vec::new();
            let g=16777216f32;
            for (areas,denom,expected) in [
                ([1.,1.,16777214.],16777216.,[1,2,8388608]),
                ([1.,1.,16777214.],33554432.,[1,2,4194304]),
                ([16777216.,1e-12,1e-12],16777216.,[8388606,8388607,8388608]),
                ([1.,1.,8388606.],8388608.,[1,2,8388608]),
                ([1.,1.,1.],8388608.,[1,2,3]),
                ([1.,1.,1.],16777216.,[0,0,0]),
            ]{
                let mut e=Emitters::default();
                for (id,a) in areas.into_iter().enumerate(){
                    e.push(2,8191+id as u32,triangle_light_areas(&triangle(a),IDENTITY).next().unwrap());
                }
                let mut t=vec![];
                let inv=0.5/denom;
                assert_eq!(e.append(&mut t,inv).to_bits(),0);
                if expected[2]!=0{
                    assert_eq!(t[0].to_bits(),3);
                    assert_eq!(t[1],t[10]);
                    assert_eq!([t[4],t[7],t[10]].map(|v|(v*g) as u32),expected);
                }else{assert_eq!(t,[0.,0.]); t.resize(11,0.);}
                t.push(inv);
                bytes.extend(t.iter().flat_map(|v|v.to_le_bytes()));
            }
            std::fs::write("large72-cdf.bin",bytes).unwrap();
        }

        #[test]
        fn eligible_subset_can_lose_and_regain_support_without_stale_words()->Result<()>{
            let shape=Shape{base:0,count:1,stride:0,channel:0,mat:0};
            let records=[record(0,14),record(0,63),record(1,2),record(0,14)].concat();
            let mut lights=motion::AreaLights::new(true,1);
            lights.push(0,true);
            lights.push(1,false);
            lights.push(2,false);
            let mut t=vec![17.];
            for hit in [0.,16777214.,0.,8388606.,0.]{
                let geom=[triangle(1.),triangle(hit)].concat();
                let weights=lights.rebuild(&[shape,Shape{base:3,..shape}],&[true],&records,&geom,&mut t)?;
                assert_eq!(weights[1],0.5/(2.+hit));
                assert_eq!(weights[2].to_bits(),1);
                if hit==16777214.{assert_eq!(t,[17.,0.,0.]);}else{
                    assert_eq!((t.len(),t[1].to_bits(),t[3].to_bits(),t[6].to_bits()),(9,2,1,0));
                    assert_eq!(t[2],if hit==0.{0.5}else{2./16777216.});
                }
                eprintln!("support hit-only area={hit}, count={} probability={}",t[1].to_bits(),t[2]);
            }
            Ok(())
        }
    }
}
