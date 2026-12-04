# Showcase 3: Articulated Robotic Arm with Real 3-Bone FABRIK IK + Native Blender Armature Export
units("m")
timeline(fps=30, frames=60)
env("studio_softbox", strength=1.0)

floor = plane(8, 8) | mat("concrete", scale=3.0)
pedestal = cyl(0.42, 0.18, segs=36) | bevel(0.02, sel="top_rim", segs=2) | ground() | mat("matte_black")

rig("robot_arm") {
  bone("base", head=(0, 0, 0.18), tail=(0, 0, 0.55))
  bone("upper", parent="base", tail=(0, 0, 1.25))
  bone("forearm", parent="upper", tail=(0, 0.65, 1.25))
}

turret = cyl(0.20, 0.37, segs=28) | move(0, 0, 0.365) | attach("robot_arm.base") | mat("titanium")
upper_arm = capsule(0.095, 0.78, segs=20) | move(0, 0, 0.90) | attach("robot_arm.upper") | mat("car_paint", color=#e85a1b)
joint_elbow = sphere(0.115, segs=20, rings=14) | move(0, 0, 1.25) | attach("robot_arm.upper") | mat("chrome")
forearm_link = capsule(0.075, 0.70, segs=20) | rot(90, 0, 0) | move(0, 0.325, 1.25) | attach("robot_arm.forearm") | mat("brushed_aluminum")
gripper = box(0.14, 0.18, 0.10) | bevel(0.015, sel="all", segs=2) | move(0, 0.68, 1.25) | attach("robot_arm.forearm") | mat("emissive_cyan", emission_strength=4.5)

target_crate = box(0.28, 0.28, 0.28) | bevel(0.02, sel="all", segs=2) | move(0.55, 0.65, 0.14) | mat("oak_wood")

light_area("key", pos=(3.0, -3.2, 4.2), target=(0, 0.2, 0.8), size=(2.2, 2.2), energy=200, color=#fff8f0)
light_area("rim", pos=(-2.8, 3.0, 3.0), target=(0, 0.2, 0.8), size=(2.0, 2.0), energy=120, color=#bdd8ff)
cam("hero", pos=(2.5, -2.2, 1.75), target=(0.15, 0.25, 0.78), lens=45)

ik("robot_arm", tip="forearm", 0..30, from=(0.0, 0.65, 1.25), to=(0.55, 0.65, 0.42), ease="cubic_in_out")
ik("robot_arm", tip="forearm", 30..60, from=(0.55, 0.65, 0.42), to=(-0.50, 0.70, 1.05), ease="cubic_in_out")
