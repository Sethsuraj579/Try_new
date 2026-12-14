from std.math import sqrt
from crystalfx.vec import Vec3


# FORMULA: ray  p(t) = o + t d
def ray_at(o: Vec3, d: Vec3, t: Float64) -> Vec3:
    return o + d * t


# FORMULA: sphere hit  dot(p(t)-c, p(t)-c) = R^2  -> quadratic in t
def ray_sphere(o: Vec3, d: Vec3, c: Vec3, r: Float64) -> Float64:
    var oc = o - c
    var a = d.dot(d)
    var b = 2.0 * oc.dot(d)
    var cc = oc.dot(oc) - r * r
    var disc = b * b - 4.0 * a * cc
    if disc < 0.0:
        return -1.0
    var s = sqrt(disc)
    var t0 = (-b - s) / (2.0 * a)
    if t0 > 0.0:
        return t0
    var t1 = (-b + s) / (2.0 * a)
    if t1 > 0.0:
        return t1
    return -1.0


# FORMULA: perspective projection  x_s = f x / z,  y_s = f y / z
def project_perspective(p: Vec3, f: Float64) -> Vec3:
    return Vec3(f * p.x / p.z, f * p.y / p.z, p.z)


# FORMULA: barycentric coordinates (alpha, beta, gamma) of p in triangle abc
def barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    var v0 = b - a
    var v1 = c - a
    var v2 = p - a
    var d00 = v0.dot(v0)
    var d01 = v0.dot(v1)
    var d11 = v1.dot(v1)
    var d20 = v2.dot(v0)
    var d21 = v2.dot(v1)
    var denom = d00 * d11 - d01 * d01
    var beta = (d11 * d20 - d01 * d21) / denom
    var gamma = (d00 * d21 - d01 * d20) / denom
    return Vec3(1.0 - beta - gamma, beta, gamma)


# FORMULA: p = alpha A + beta B + gamma C
def barycentric_interpolate(w: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    return a * w.x + b * w.y + c * w.z
