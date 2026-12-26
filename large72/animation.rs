#[cfg(test)]
#[allow(non_snake_case,dead_code)]
mod review_large72_animation {
    use std::cell::Cell;
    type Retained<T>=T;
    struct NSString;
    impl NSString {fn from_str(_: &str)->Self{Self}}
    struct Queue{next:Cell<usize>,fail_at:usize}
    struct CmdBuf{id:usize,state:Cell<MTLCommandBufferStatus>}
    #[derive(Clone,Copy,PartialEq)]
    enum MTLCommandBufferStatus{New,Completed,Error}
    struct Failure;
    impl Failure {fn localizedDescription(&self)->String{"stage failed".into()}}
    impl CmdBuf{
        fn setLabel(&self,_:Option<&NSString>){}
        fn waitUntilCompleted(&self){}
        fn error(&self)->Option<Failure>{Some(Failure)}
        fn status(&self)->MTLCommandBufferStatus{self.state.get()}
        fn commit(&self){self.state.set(MTLCommandBufferStatus::Completed)}
        fn GPUStartTime(&self)->f64{10.+self.id as f64}
        fn GPUEndTime(&self)->f64{11.+self.id as f64}
    }
    impl Queue {
        fn commandBuffer(&self)->Option<CmdBuf>{
            let id=self.next.get();
            self.next.set(id+1);
            (id!=self.fail_at).then_some(CmdBuf{id,state:Cell::new(MTLCommandBufferStatus::New)})
        }
    }
    //@COMMANDS
    //@CHECK
    #[test]
    fn seven_stages_accept_only_complete_chains(){
        let queue=|fail_at| Queue{next:Cell::new(0),fail_at};
        for i in 0..7{
            assert!(FilterCommands::allocate(&queue(i),true).is_err());
            let c=FilterCommands::allocate(&queue(7),true).unwrap();
            assert_eq!(c.0.len(),7);
            c.commit();
            assert_eq!(c.interval(11.).unwrap(),(11.,17.));
            assert!(c.completed());
            c.0[i].state.set(MTLCommandBufferStatus::Error);
            assert!(c.interval(0.).is_err());
            assert!(!c.completed());
        }
        assert_eq!(FilterCommands::allocate(&queue(1),false).unwrap().0.len(),1);
        eprintln!("NN failure injection: 7 allocation and 7 completion errors rejected");
    }
    //@LIMIT
    const TIERS:usize=4;
    //@PLAN
    #[test]
    fn paced_compact_suffix_obeys_one_sample_budget(){
        assert_eq!(animation_batch_limit(true,true,4),4);
        let mut gaps=0;
        for (npx,lanes) in [(16usize,8usize),(1920*1080,259200)]{
            let plan=Plan::new(npx,0,[8;4],[lanes as u32,0,0,0]).unwrap();
            let batch=animation_batch_limit(true,false,anim_wf_batch(lanes,8,0,0.));
            let full=animation_batch_limit(true,false,anim_wf_batch(npx,0,0,0.));
            assert_eq!((batch,full),(1,1));
            let need_paths=lanes*batch as usize;
            for cap in [need_paths,npx]{
                let available=need_paths.max(cap.min(npx));
                let sizes:Vec<_>=batches(Some(&plan),npx,8,batch,full,available,batch).map(|s|s.samples).collect();
                eprintln!("paced pixels={npx} live={lanes} capacity={cap} samples={sizes:?}");
                assert_eq!(sizes.iter().sum::<u32>(),8);
                if sizes.iter().any(|&s|s>1){gaps+=1;}
            }
        }
        assert_eq!(gaps,0,"compact repair repacked samples on a warm pool");
    }
}
