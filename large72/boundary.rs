        #[test]
        fn grass_geometry_and_source_offsets_across_many_instances(){
            use build_budget::{Batch,Meshes,TRIANGLES,SEGMENTS};
            assert_eq!((TRIANGLES,SEGMENTS),(8192,32768));
            let (mut base,mut total)=(0,0);
            let mut assets=Vec::new();
            for count in [20160,12936,23548,8191,8192,8193,65537,1696128] {
                assets.push(Shape{base,count,stride:0,mat:0,channel:1});
                base+=3*count;
            }
            let grass=Meshes::new(&assets[..3]).unwrap();
            let mut batches=vec![];
            let mut batch=Batch::default();
            for s in &grass.shapes{
                let prev=batch.triangles;
                if batch.push(*s,1).unwrap(){batches.push(prev);}
                total+=s.count;
            }
            batches.push(batch.triangles);
            assert_eq!(total,56644);
            assert!(batches.iter().all(|&b|b<=8192));
            eprintln!("grass 56644 triangles geometry batches={batches:?}, assuming non-binding scratch");
            let mesh=Meshes::new(&assets).unwrap();
            let mut desc:Vec<_>=(0..assets.len()*3).map(|src|{
                let mut d=instance((src%assets.len())as u32,[0.;3],IDENTITY);
                d.mask=14+(src as u32%2)*16;d
            }).collect();
            let mut records=vec![0;desc.len()*64];
            for (i,d) in desc.iter().enumerate(){
                let j=i*64;
                records[j+48..j+52].copy_from_slice(&(d.accelerationStructureIndex as f32).to_le_bytes());
                records[j+52..j+56].copy_from_slice(&(d.mask as f32).to_le_bytes());
                records[j+56..j+60].copy_from_slice(&0.375f32.to_le_bytes());
            }
            let mut copies=vec![];
            mesh.expand(&mut desc,&mut records,&mut copies).unwrap();
            let mut count=0usize;
            let mut next=vec![0;assets.len()*3];
            for (id,d) in desc.iter().enumerate(){
                let f=|offset:usize|f32::from_le_bytes(records[id*64+offset..id*64+offset+4].try_into().unwrap());
                let (src,first)=if f(52)<0.{((-f(52)) as usize-1,f(56) as u32)}else{(id,0)};
                let asset=&assets[src%assets.len()];
                let shape=&mesh.shapes[d.accelerationStructureIndex as usize];
                assert_eq!(f(48) as usize,src%assets.len());
                assert_eq!(desc[src].mask,d.mask);
                assert_eq!(next[src],first);
                assert_eq!(asset.base+first*3,shape.base);
                next[src]+=shape.count;
                count+=shape.count as usize;
            }
            for (i,&end) in next.iter().enumerate(){assert_eq!(end,assets[i%assets.len()].count);}
            eprintln!("geometry {} placements {} physical {} covered triangles with all source spans contiguous",next.len(),desc.len(),count);
        }
