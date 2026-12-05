// Feature references: official examples are linked, not copied.
export const families={
 product:'webgl_materials_standard',physical:'webgl_materials_physical_transmission',
 instances:'webgl_instancing_performance',morph:'webgl_morphtargets',
 skin:'webgl_animation_skinning_blending',mixer:'webgl_animation_keyframes',
 camera:'webgl_camera',geometry:'webgl_geometry_dynamic',
 texture:'webgl_materials_texture_canvas',effects:'webgl_buffergeometry_points'
};
export const cases=Object.entries(families).flatMap(([family,example])=>[0,1,2].map(variant=>({id:family+'-'+variant,family,variant,reference:'https://threejs.org/examples/#'+example})));

cases.push({id:"effects-3",family:"effects",variant:3,reference:"https://threejs.org/examples/#webgl_postprocessing_unreal_bloom"});
