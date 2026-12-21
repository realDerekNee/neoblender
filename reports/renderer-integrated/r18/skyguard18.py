from edit18 import *
def guard(s):
    return rep(s,'''        if t == "TEX_SKY" and self.instanced:
            from sky_coefficients import coefficients
            require(n.sky_type == "HOSEK_WILKIE", "unsupported analytical sky model")
            require(n.inputs["Vector"].is_linked, "unbound sky vector")''','''        if t == "TEX_SKY" and self.instanced:
            require(getattr(n, "sky_type", None) == "HOSEK_WILKIE"
                    and n.inputs.get("Vector") is not None and n.inputs["Vector"].is_linked,
                    "TEX_SKY requires a dedicated texture evaluator for this model or coordinate")
            from sky_coefficients import coefficients''')
for old,new in [('candidate','validated'),('density','matched')]:
    edit(old,new,{'bench/huge/bridge/node_graph.py':guard})
