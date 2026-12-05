timeline(fps=30, frames=40)
rig("arm") {
  bone("base", head=(0, 0, 0), tail=(0, 0, 0.4))
  bone("upper", parent="base", tail=(0, 0, 1.2))
  bone("forearm", parent="upper", tail=(0, 0.7, 1.2))
}
base_link = cyl(0.15, 0.4, segs=32) | move(0, 0, 0.2) | attach("arm.base") | mat("matte_black")
upper_link = box(0.12, 0.12, 0.8) | move(0, 0, 0.8) | attach("arm.upper") | mat("car_paint")
forearm_link = box(0.1, 0.7, 0.1) | move(0, 0.35, 1.2) | attach("arm.forearm") | mat("brushed_aluminum")
ik("arm", tip="forearm", 0..40, from=(0, 0.7, 1.2), to=(0.5, 0.5, 0.6), ease="linear")
