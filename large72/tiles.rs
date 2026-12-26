
#[cfg(test)]
mod review_large72_seams {
    use super::*;
    // Finite-radius stand-in, verifies gather/scatter only. The second pass
    // consumes the first pass across tile boundaries as the colour network does.
    fn apply(src:&[Pixel],w:usize,h:usize)->Vec<Pixel>{
        (0..src.len()).map(|i|{
            let (x,y)=(i%w,i/w);
            let mut p=src[i];
            for d in [1,16,95,96]{
                let a=src[y.saturating_sub(d)*w+x.saturating_sub(d)];
                let b=src[(y+d).min(h-1)*w+(x+d).min(w-1)];
                for k in 0..3 {p[k]=0.5*p[k]+0.25*(a[k]+b[k]);}
            }
            p
        }).collect()
    }
    #[test]
    fn full_neighbourhood_in_both_passes(){
        for (w,h) in [(321,320),(1201,289),(311,713),(1333,93),(1,102401)]{
            let l=Layout::new("metal",(w,h,6,Guides::Prefilter,true,true,None)).unwrap();
            let (tw,th)=l.shape();
            let mut src:Vec<_>=(0..w*h).map(|i|[(i%337) as f32, (i%53) as f32, i as f32]).collect();
            for _ in 0..2{
                let got=l.collect(|offset,block|{
                    l.gather(&src,offset,block);
                    block.copy_from_slice(&apply(block,tw,th));
                    Some(())
                }).unwrap();
                src=apply(&src,w,h);
                assert!(src==got,"seam at {w}x{h}");
            }
            eprintln!("seams {w}x{h} both passes exact");
        }
    }
}
