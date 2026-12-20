"""A deterministic lower bound independent of both tracers and any tie-breaking code."""
from math import acos, asin, degrees, sqrt


def bound():
    # Include full Blackman-Harris support in the centre 28 by 10 crop.
    u = (13.5+1.5)*.2/96
    v = (4.5+1.5)*.2/96
    norm_max = sqrt(1+u*u+v*v)
    near, far = (3-v)/sqrt(10), (3+v)/sqrt(10)
    down_min, down_max = (1-3*v)/sqrt(10), (1+3*v)/sqrt(10)
    z_min = 1-2.5*down_max/near
    z_max = 1-2.5*down_min/far
    eta = 1.5
    ci_min, ci_max = near/norm_max, far
    ct_min, ct_max = [sqrt(1-(1-c*c)/eta**2) for c in (ci_min,ci_max)]
    # First transmission crosses the bottom before the back wall, even
    # allowing for the positive 0.2 mm gap. The tilted ray misses both sides.
    slope_min = down_min/(norm_max*eta)
    slope_max = down_max/(eta*ct_min)
    assert 0.0002 < z_min <= z_max < slope_min
    assert u*(3.5/near+1/(eta*ct_min)) < 1
    assert slope_max+down_max/near+.0002 < 1
    incidence = degrees(acos(down_max/eta))
    critical = degrees(asin(1/eta))
    assert incidence > critical
    # Fresnel bound by monotonicity of (a-b)/(a+b) in a and b.
    assert eta*ci_min > ct_max and eta*ct_min > ci_max
    def worst(c0,c1):
        t0,t1=[sqrt(1-(1-c*c)/eta**2) for c in (c0,c1)]
        rs = ((eta*t1-c0)/(eta*t1+c0))**2
        rp = ((eta*c1-t0)/(eta*c1+t0))**2
        return (rs+rp)/2
    # Bound each continuous interval, including both ends.
    edges = [ci_min+(ci_max-ci_min)*i/128 for i in range(129)]
    lower = (1-max(map(worst, edges[:-1], edges[1:])))**2
    # No throughput factor is lost on the internal reflection. The two
    # refraction Jacobians cancel. All longer paths add nonnegative light.
    assert lower > .92
    return dict(incidence_min_deg=incidence, critical_deg=critical,
                max_entry_height=z_max, min_descent=slope_min,
                single_path_lower_bound=lower)


if __name__=='__main__':
    import json
    print(json.dumps(bound(),indent=2))
