
// Isolated probe of cumulative roulette across the actual mesh boundaries.
pub(super) fn edge_flight(tp:V, b:&FogBox, sigma:V, o:V,d:V,end:f32,g:f32,u:[f32;4], chance:&mut f32)->(V,Option<(f32,V)>){
    let Some((lo,hi))=segment(b,o,d,end) else {return ([1.;3],None)};
    let mut w=[1.;3]; let mut draw=u[1]; let mut a=lo;
    let l=b.liquid.as_ref().unwrap();
    let wall=bounds(l.shell_center,l.shell_size,o,d,hi);
    let wet=bounds(l.center,l.size,o,d,hi);
    let mut q=if lo>0. {super::maxc(tp).clamp(0.,1.).sqrt()}else{1.};
    while a<hi {
        let ((shell,z),(liquid,r))=if let Some(m)=&l.interfaces {
            let s=m.shell.crossings(o,d,a,hi);
            let v=m.liquid.crossings(o,d,a,hi);
            ((s.inside,s.next),(v.inside,v.next))
        }else{
            (next_box(wall,a,hi),next_box(wet,a,hi))
        };
        let stop=z.min(r).min(hi);
        assert!(stop>a);
        let scatter=if liquid{l.scatter}else if shell{[0.;3]}else{sigma};
        let ext=if liquid{add(l.scatter,l.absorb)}else{scatter};
        let carry=scale(tp,1./q.max(1e-30));
        q*=super::maxc(super::mul(carry,w)).clamp(0.,1.).sqrt();
        if let Some(dt)=flight_span(ext,scatter,stop-a,carry,&mut w,u[0],&mut draw){
            *chance=if super::study(64){1.}else{q};
            return (w,Some((a+dt,direction(d,if liquid{l.g}else{g},u))));
        }
        a=stop;
    }
    if hi<end{q*=super::maxc(super::mul(scale(tp,1./q.max(1e-30)),w)).clamp(0.,1.).sqrt();}
    *chance=q;
    (w,None)
}
