
#[cfg(test)]
mod review_large72 {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    static BYTES: AtomicUsize = AtomicUsize::new(0);
    static FAIL_DISPATCH: AtomicUsize = AtomicUsize::new(0);
    static FAILED: AtomicBool = AtomicBool::new(false);
    // No hardware calls. Handles are opaque non-null tokens, never dereferenced.
    unsafe extern "C" fn make(_:i32)->Handle { 1usize as Handle }
    unsafe extern "C" fn op(_:Handle){}
    unsafe extern "C" fn execute(_:Handle){
        let id=COUNT.fetch_add(1,Ordering::SeqCst)+1;
        if FAIL_DISPATCH.load(Ordering::SeqCst)==id{FAILED.store(true,Ordering::SeqCst);}
    }
    unsafe extern "C" fn err(_:Handle,_:*mut *const c_char)->i32 {i32::from(FAILED.swap(false,Ordering::SeqCst))}
    unsafe extern "C" fn buf(_:Handle,_:usize)->Handle{ 1usize as Handle }
    unsafe extern "C" fn write(_:Handle,_:usize,n:usize,_:*const c_void){BYTES.fetch_add(n,Ordering::SeqCst);}
    unsafe extern "C" fn read(_:Handle,_:usize,n:usize,_:*mut c_void){BYTES.fetch_add(n,Ordering::SeqCst);}
    unsafe extern "C" fn filter(_:Handle,_:*const c_char)->Handle{ 1usize as Handle }
    unsafe extern "C" fn image(_:Handle,_:*const c_char,_:Handle,_:i32,_:usize,_:usize,_:usize,_:usize,_:usize){}
    unsafe extern "C" fn boolean(_:Handle,_:*const c_char,_:bool){}
    unsafe extern "C" fn integer(_:Handle,_:*const c_char,_:i32){}
    unsafe extern "C" fn float(_:Handle,_:*const c_char,_:f32){}
    static API: Api=Api{
        oidnNewDevice:make, oidnCommitDevice:op, oidnGetDeviceError:err,
        oidnNewBuffer:buf, oidnWriteBuffer:write, oidnReadBuffer:read, oidnReleaseBuffer:op,
        oidnNewFilter:filter, oidnSetFilterImage:image, oidnSetFilterBool:boolean,
        oidnSetFilterInt:integer, oidnSetFilterFloat:Some(float), oidnCommitFilter:op,
        oidnExecuteFilter:execute, queued_filters:None, oidnReleaseFilter:op,
    };
    fn device()->Device{Device{api:&API, dev:1usize as Handle, kind:"metal",plans:vec![],still_seed:None}}
    pub(super) fn mock()->&'static Mutex<Device>{
        static D:OnceLock<Mutex<Device>>=OnceLock::new();
        D.get_or_init(|| Mutex::new(device()))
    }
    fn counts()->(usize,usize){(COUNT.swap(0,Ordering::SeqCst),BYTES.swap(0,Ordering::SeqCst))}
    fn key(w:usize,h:usize)->Key{(w,h,6,Guides::Prefilter,true,true,None)}
    #[test]
    fn same_guides_are_not_filtered_twice(){
        let mut missed=0;
        for (w,h,edit) in [(320,320,true),(321,320,true),(1280,720,true),(1920,1080,false)]{
            let k=key(w,h);
            assert!(retain_guides(k,edit,!edit));
            let mut d=device();
            let mut c=vec![[0.25;3];w*h];
            let a=vec![[0.6;3];w*h];
            let mut n=vec![[0.,0.,1.];w*h];
            let mut counts_by_frame=vec![];
            counts();
            for i in 0..3{
                if i==2 {n[0]=[1.,0.,0.];}
                c[0]=[0.2*(i+1) as f32;3];
                unsafe {run(&mut d,edit,k,&c,Some(&a),Some(&n),Some(3))}.unwrap();
                counts_by_frame.push(counts());
            }
            eprintln!("guide {w}x{h} edit={edit} (calls, rw bytes) fresh/relit/changed={counts_by_frame:?}");
            let first=counts_by_frame[0].0;
            assert_eq!(first, counts_by_frame[2].0);
            if counts_by_frame[1].0*3!=first {missed+=1;}
        }
        assert_eq!(missed,0,"unchanged exact inputs still pay for two prefilters");
    }
    #[test]
    fn warm_one_window_per_network(){
        let mut repeats=0;
        for (w,h) in [(320,320),(321,320),(1280,720),(1920,1080)]{
            let k=key(w,h);
            counts();
            spawn_gpu_build(k);
            let start=std::time::Instant::now();
            while BUILDING.lock().unwrap().contains(&k){
                assert!(start.elapsed().as_secs() < 15);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            assert!(mock().lock().unwrap().plans.iter().any(|p|p.key==k));
            let (calls,rw)=counts();
            eprintln!("warm {w}x{h} calls={calls} rw bytes={rw}");
            if calls!=3 {repeats+=1;}
        }
        assert_eq!(repeats,0,"repeated the same zero tile on the same 3 filters");
    }
    #[test]
    fn one_finite_highlight_keeps_global_scale(){
        let (w,h)=(321,320);
        let mut c=vec![[1.;3];w*h];
        for y in 0..16 {c[y*w+305..y*w+321].fill([1e37;3]);}
        let scale=crate::denoiser::oidn_autoexposure(w,h,&c);
        let reference=0.18/1e37f64.powf(1./420.);
        let g=vec![[0.;3];w*h];
        counts();
        let ok=unsafe {run(&mut device(),false,key(w,h),&c,Some(&g),Some(&g),None)}.is_some();
        eprintln!("highlight reference={reference:.8} computed={scale} success={ok} dispatches={}",counts().0);
        assert!(ok && (scale as f64-reference).abs()<1e-5);
    }
    #[test]
    fn failed_tiles_evict_the_entire_snapshot_then_rebuild_on_retry(){
        let (w,h)=(321,320);
        let k=key(w,h);
        let mut c=vec![[0.5;3];w*h];
        let mut a=vec![[0.8;3];w*h];
        let n=vec![[0.,0.,1.];w*h];
        let render=|d:&mut Device, color:&[[f32;3]], alb:&[[f32;3]], target|{
            counts();
            FAIL_DISPATCH.store(target,Ordering::SeqCst);
            let image=unsafe{run(d,true,k,color,Some(alb),Some(&n),None)};
            FAIL_DISPATCH.store(0,Ordering::SeqCst);
            (image.map(|v|v.len()),counts().0)
        };
        let mut d=device();
        assert_eq!(render(&mut d,&c,&a,0),(Some(w*h),6));
        for i in 1..=6{
            a[w*h-1][0]+=0.001;
            assert_eq!(render(&mut d,&c,&a,i),(None,i));
            assert!(d.plans.is_empty());
            assert_eq!(render(&mut d,&c,&a,0),(Some(w*h),6));
            assert_eq!(render(&mut d,&c,&a,0),(Some(w*h),2));
        }
        for i in 1..=2{
            c[0][2]+=0.2;
            assert_eq!(render(&mut d,&c,&a,i),(None,i));
            assert!(d.plans.is_empty());
            assert_eq!(render(&mut d,&c,&a,0),(Some(w*h),6));
        }
        eprintln!("recovery: 6 fresh and 2 cached tile errors, no partial output, full retry on same device");
    }
}
