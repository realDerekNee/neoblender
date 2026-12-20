        if super::study(1) {
            let tr=scale(ext,a-b).map(f32::exp);
            if super::maxc(scatter)==0. { weight=super::mul(weight,tr); continue; }
            let carry=super::mul(weight,tp);
            let mut prob:V=std::array::from_fn(|i|carry[i].abs()*(tr[i]+scatter[i]/ext[i].max(1e-30)*(1.-tr[i])*carry[i]));
            let sum=prob.iter().sum::<f32>();
            prob=if sum>1e-20 {scale(prob,1./sum)} else {[1./3.;3]};
            let mass=super::mul(prob,tr.map(|x|1.-x));
            let event=mass.iter().sum::<f32>().clamp(0.,1.);
            if draw>=event || event<=0. {
                let inv=1./(1.-event).max(1e-30);
                draw=((draw-event)*inv).min(f32::from_bits(0x3f7fffff));
                weight=super::mul(weight,scale(tr,inv)); continue;
            }
            let r=u[0]*event;
            let mut k=if r<mass[0] {0} else if r<mass[0]+mass[1] {1} else {2};
            if mass[k]<=0. { k=if mass[1]>0. {1} else if mass[0]>0. {0} else {2}; }
            let dt=(-(1.-draw/event*(1.-tr[k])).max(1e-30).ln()/ext[k].max(1e-30)).min(b-a);
            let tr=scale(ext,-dt).map(f32::exp);
            let pdf=dot(prob,super::mul(ext,tr)).max(1e-30);
            return (scale(super::mul(weight,super::mul(scatter,tr)),1./pdf),Some((a+dt,direction(d,g,u))));
        }
