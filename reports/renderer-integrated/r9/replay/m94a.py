from h9 import *
r=Path('crates/neoblender-render/src')
sol={'metal_pt.rs':'a'*13,'metal_pt.metal':'aaa'}
for f in sol:resolve([r/f],sol,None)
p=r/'metal_pt.rs';s=p.read_text().replace('const WF_VARIANTS: usize = 64 * (FIXED_LIGHTS + 1);','const WF_VARIANTS: usize = 512 * (1 + 2 * MAX_RECT_ENTRIES as usize + FIXED_LIGHTS);').replace('0..512 * (1 + 2 * MAX_RECT_ENTRIES)','0..WF_VARIANTS')
s=s.replace('    projected: bool,\n}', '    projected: bool,\n    animation_lights: u32,\n}',1).replace('projected: eligible && rect == 2,','projected: eligible && rect == 2,\n            animation_lights: 0,').replace('let layout = if self.projected {','let layout = if self.animation_lights != 0 {\n            2 * MAX_RECT_ENTRIES + self.animation_lights\n        } else if self.projected {')
s=s.replace('        let fixed_lights = fixed_light_count(animation_lights);\n','')
s=s.replace('fc.setConstantValue_type_atIndex(NonNull::from(&mask).cast(), MTLDataType::UInt, 14);','fc.setConstantValue_type_atIndex(NonNull::from(&mask).cast(), MTLDataType::UInt, 14);\n            fc.setConstantValue_type_atIndex(NonNull::from(&shade.animation_lights).cast(), MTLDataType::UInt, 16);')
i=s.index('ShadeSpec::default()',s.index('if use_wf || repair.is_some()'))
s=s[:i]+s[i:].replace('ShadeSpec::default(),','ShadeSpec { animation_lights: if repair.is_some() { fixed_light_count(params.n_sel) } else { 0 }, ..Default::default() },',1)
p.write_text(s)
p=r/'metal_pt.metal';s=p.read_text().replace('constant bool FC_TABLE [[function_constant(15)]];', 'constant bool FC_TABLE [[function_constant(15)]];\nconstant uint FC_ANIM_LIGHTS [[function_constant(16)]];')
s=s.replace('uint n = FC_RECT_ENTRIES != 0u ? FC_RECT_ENTRIES : c.P->n_sel;', 'uint n = FC_RECT_ENTRIES != 0u ? FC_RECT_ENTRIES : (FC_ANIM_LIGHTS ? FC_ANIM_LIGHTS : c.P->n_sel);')
p.write_text(s)
