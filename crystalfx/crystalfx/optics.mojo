from std.math import sqrt, exp, pow, asin, sin
from crystalfx.vec import Vec3


# FORMULA: Lambert diffuse  max(0, n.l)
def lambert(n: Vec3, l: Vec3) -> Float64:
    return max(0.0, n.dot(l))


def reflect(i: Vec3, n: Vec3) -> Vec3:
    return i - n * (2.0 * i.dot(n))


# FORMULA: Phong specular  (r.v)^s,  r = 2(n.l)n - l
def phong(n: Vec3, l: Vec3, v: Vec3, shininess: Float64) -> Float64:
    if n.dot(l) <= 0.0:
        return 0.0
    var r = n * (2.0 * n.dot(l)) - l
    return pow(max(0.0, r.dot(v)), shininess)


# FORMULA: Blinn specular  (n.h)^s,  h = normalize(l + v)
def blinn_phong(n: Vec3, l: Vec3, v: Vec3, shininess: Float64) -> Float64:
    if n.dot(l) <= 0.0:
        return 0.0
    var h = (l + v).normalized()
    return pow(max(0.0, n.dot(h)), shininess)


# FORMULA: R0 = ((eta1 - eta2)/(eta1 + eta2))^2
def r0_from_eta(eta1: Float64, eta2: Float64) -> Float64:
    var r = (eta1 - eta2) / (eta1 + eta2)
    return r * r


# FORMULA: Fresnel (Schlick)  F = R0 + (1 - R0)(1 - cos(theta))^5
def schlick(cos_theta: Float64, r0: Float64) -> Float64:
    var c = min(1.0, max(0.0, cos_theta))
    return r0 + (1.0 - r0) * pow(1.0 - c, 5.0)


# FORMULA: Snell's law  eta1 sin(theta1) = eta2 sin(theta2); returns -1 on total internal reflection
def snell_angle(theta1: Float64, eta1: Float64, eta2: Float64) -> Float64:
    var s = eta1 * sin(theta1) / eta2
    if s > 1.0:
        return -1.0
    return asin(s)


# Vector form of Snell's law. i: unit incident dir, n: unit normal facing the incoming ray.
# eta_ratio = eta1 / eta2. Returns the zero vector on total internal reflection.
def refract(i: Vec3, n: Vec3, eta_ratio: Float64) -> Vec3:
    var cosi = -n.dot(i)
    var sin2t = eta_ratio * eta_ratio * (1.0 - cosi * cosi)
    if sin2t > 1.0:
        return Vec3(0.0, 0.0, 0.0)
    var cost = sqrt(1.0 - sin2t)
    return i * eta_ratio + n * (eta_ratio * cosi - cost)


# FORMULA: Beer-Lambert  I = I0 exp(-eps c l)
def beer_lambert(i0: Float64, eps: Float64, c: Float64, l: Float64) -> Float64:
    return i0 * exp(-eps * c * l)


def beer_lambert_rgb(eps_c: Vec3, l: Float64) -> Vec3:
    return Vec3(exp(-eps_c.x * l), exp(-eps_c.y * l), exp(-eps_c.z * l))
