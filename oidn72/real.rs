
#[cfg(test)]
mod review_cpu_oidn72 {
    use super::*;
    // A real CPU device in both arms. Only the host schedule label changes.
    fn cpu(schedule:&'static str)->Device{
        new_device(api().expect("OIDN"),OIDN_DEVICE_TYPE_CPU,schedule).unwrap().into_inner().unwrap()
    }
    pub(super) fn fixture(w:usize,h:usize)->[Vec<[f32;3]>;3]{
        let mut c=vec![];
        let mut a=vec![];
        let mut n=vec![];
        let mut s=17u32;
        let mut u=||{s=s.wrapping_mul(1664525).wrapping_add(1013904223); (s>>8) as f32/16777216.};
        for y in 0..h{
            for x in 0..w{
                let t=if (x/37+y/19)%2==0{0.05}else{0.95};
                let sun=if (x+3*y)%113==0 {32.} else {0.};
                let v=(x as f32/w as f32).powi(5);
                c.push([v*3.+t*u()+sun,0.1+0.6*u()+sun,0.2+v*t*u()]);
                a.push([t,0.3+u()*0.03,0.4+u()*0.1]);
                n.push(if x>y{[0.,0.8,0.6]}else{[0.,0.,1.]});
            }
        }
        [c,a,n]
    }
    #[test]
    fn actual_two_pass_cpu_network(){
        let mut full=cpu("cpu");
        let mut tiled=cpu("metal");
        for (w,h) in [(321,320),(513,341),(640,480),(337,433)]{
            let [mut c,a,n]=fixture(w,h);
            let k:Key=(w,h,6,Guides::Prefilter,true,true,None);
            let (xs,ys)=tiles::edges(k);
            for (case,scale) in [("fixed",Some(0.7f32)),("auto",None),("relit",None)] {
                if case=="relit"{for px in &mut c {for v in px{*v*=8.;}}}
                let mut key=k;
                key.6=scale.map(f32::to_bits);
                let compare=|d:&mut Device|unsafe{run(d,true,key,&c,Some(&a),Some(&n),None)}.unwrap();
                let left=compare(&mut full);
                let right=compare(&mut tiled);
                let exposure=scale.unwrap_or_else(||crate::denoiser::oidn_autoexposure(w,h,&c));
                let mut manual_key=key; manual_key.6=Some(exposure.to_bits());
                let manual=unsafe {run(&mut full,false,manual_key,&c,Some(&a),Some(&n),None)}.unwrap();
                let repeat=compare(&mut tiled);
                let cold=compare(&mut cpu("metal"));
                let neq=|im:&Vec<[f32;3]>|right.iter().zip(im).filter(|(p,q)|p!=q).count();
                eprintln!("control {w}x{h} {case} scale={exposure:?} vs full at same scale={} vs repeat={} vs fresh={}",neq(&manual),neq(&repeat),neq(&cold));
                assert_eq!(neq(&manual),0);
                assert_eq!(neq(&repeat),0);
                assert_eq!(neq(&cold),0);
                let mut count=[0usize;2];
                let mut peak=[0f32;2];
                let mut sum=[0f64;2];
                let mut changed=0;
                for (i,(p,q)) in left.iter().zip(&right).enumerate(){
                    let (x,y)=(i%w,i/w);
                    let edge=(xs.iter().any(|&b|x.abs_diff(b)<=2)||ys.iter().any(|&b|y.abs_diff(b)<=2)) as usize;
                    if p!=q{changed+=1;}
                    for j in 0..3{
                        let err=(p[j]-q[j]).abs();
                        assert!(err.is_finite());
                        peak[edge]=peak[edge].max(err);
                        sum[edge]+=err as f64;
                        count[edge]+=1;
                    }
                }
                let mae=[sum[0]/count[0] as f64,sum[1]/count[1] as f64];
                eprintln!("OIDN-CPU {w}x{h} {case} changed={changed} cuts={xs:?}/{ys:?} MAE[other,seam]={mae:?} max={peak:?}");
                assert!(mae[1]<0.0001+2.*mae[0],"seam band differs disproportionately");
            }
        }
    }
}

#[cfg(test)]
#[test]
fn review_cpu_oidn72_large_relight(){
    fn cpu(schedule:&'static str)->Device{
        new_device(api().unwrap(),OIDN_DEVICE_TYPE_CPU,schedule).unwrap().into_inner().unwrap()
    }
    let mut full=cpu("cpu");
    let mut tile=cpu("metal");
    for (w,h,edit) in [(1280usize,720usize,true),(1920,1080,false)]{
        let [mut c,mut a,n]=review_cpu_oidn72::fixture(w,h);
        let key:Key=(w,h,6,Guides::Prefilter,true,true,None);
        let (xs,ys)=tiles::edges(key);
        let mut prev:Option<Vec<[f32;3]>>=None;
        for step in 0..3{
            if step==1{
                for row in c.chunks_exact_mut(w){
                    for v in &mut row[w/2..]{v[0]*=1.6;v[1]*=0.45;}
                }
            }
            if step==2{
                for y in ys[0]-5..ys[0]+6{
                    for x in xs[0]-5..xs[0]+6{a[y*w+x]=[0.,0.,0.];}
                }
            }
            let reuse=tile.plans.iter().find(|p|p.key==key).and_then(|p|p.guides.as_ref()).is_some_and(|g|g.matches(&a,&n,true));
            assert_eq!(reuse,step==1);
            let mut fixed=key;
            fixed.6=Some(crate::denoiser::oidn_autoexposure(w,h,&c).to_bits());
            let standalone=unsafe{run(&mut full,false,fixed,&c,Some(&a),Some(&n),None)}.unwrap();
            let actual=unsafe{run(&mut tile,edit,key,&c,Some(&a),Some(&n),Some(3))}.unwrap();
            let diff=actual.iter().zip(&standalone).filter(|(x,y)|x!=y).count();
            let changed=prev.as_ref().map_or(0,|v|v.iter().zip(&actual).filter(|(x,y)|x!=y).count());
            let max=actual.iter().flatten().zip(standalone.iter().flatten()).map(|(p,q)|(p-q).abs()).fold(0f32,f32::max);
            let snapshots=tile.plans.iter().filter(|p|p.guides.is_some()).count();
            eprintln!("large OIDN-CPU {w}x{h} step={step} reuse={reuse} unmatched={diff} max={max} changed={changed} snapshots={snapshots}");
            assert!(actual.iter().flatten().all(|v|v.is_finite()));
            assert_eq!(snapshots,1);
            if step>0{assert!(changed>0);}
            assert_eq!(diff,0);
            prev=Some(actual);
        }
    }
}
