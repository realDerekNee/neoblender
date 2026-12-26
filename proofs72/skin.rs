
    #[test]
    fn review72_skinned_emitter_area_tracks_a_fresh_build() {
        use neoblender_ir::{Bone, Rig, RigAttachment};
        let mut mesh = TriMesh::new(vec![[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]], vec![[0,1,2]]);
        mesh.skin_joints = vec![[0;4];3];
        mesh.skin_weights = vec![[1.,0.,0.,0.];3];
        let mut scene = scene_with(mesh,0.);
        let mut lamp = Material::default();
        lamp.emission = [1.;3];
        lamp.emission_strength = 10.;
        scene.materials.insert("studio_clay".into(),lamp);
        scene.objects.get_mut("o").unwrap().rig_attach = Some(RigAttachment {rig_id:"arm".into(),bone_name:None});
        let bone = Bone { name:"joint".into(),parent:None,head:[0.;3],tail:[0.,0.,1.],roll_deg:0. };
        scene.rigs.insert("arm".into(),Rig { id:"arm".into(),origin:Transform::IDENTITY,bones:vec![bone] });
        let mut a = EvaluatedFrame::default();
        a.bone_world.insert(("arm".into(),"joint".into()), (Mat4::IDENTITY,[0.;3],[0.,0.,1.]));
        a.object_world.insert("o".into(),Mat4::IDENTITY);
        let mut b = a.clone();
        b.frame = 1.;
        b.object_world.insert("o".into(),Mat4::from_scale(Vec3::new(0.,1.,1.)));
        let area = |v: &IncrementalSceneTris| v.tris.iter()
            .map(|p| 0.5*(p.e1[0]*p.e2[1]-p.e1[1]*p.e2[0]).abs()).sum::<f32>();
        let mut from_a = IncrementalSceneTris::for_metal(&scene,&a);
        let mut from_b = IncrementalSceneTris::for_metal(&scene,&b);
        let fresh = [area(&from_b),area(&from_a)];
        assert_eq!(fresh,[0.,0.5]);
        from_a.update_frame(&scene,&b);
        from_b.update_frame(&scene,&a);
        let inc = [area(&from_a),area(&from_b)];
        println!("skinned emitter collapsed / reopened: fresh {fresh:?}, incremental {inc:?}");
        assert_eq!(inc,fresh,"incremental geometry passed to light refresh must follow the animated mesh");
    }
