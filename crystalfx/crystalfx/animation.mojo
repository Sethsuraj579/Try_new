from std.math import sin, acos
from crystalfx.vec import Vec3, Quat, Mat4, transform_point


# FORMULA: linear interpolation  p(t) = (1 - t) p0 + t p1
def lerp(a: Float64, b: Float64, t: Float64) -> Float64:
    return (1.0 - t) * a + t * b


def lerp_vec(a: Vec3, b: Vec3, t: Float64) -> Vec3:
    return a * (1.0 - t) + b * t


def clamp01(t: Float64) -> Float64:
    return min(1.0, max(0.0, t))


# FORMULA: smoothstep easing  3t^2 - 2t^3
def smoothstep(t: Float64) -> Float64:
    var u = clamp01(t)
    return 3.0 * u * u - 2.0 * u * u * u


def binomial(n: Int, k: Int) -> Float64:
    var r = 1.0
    for i in range(1, k + 1):
        r = r * Float64(n - k + i) / Float64(i)
    return r


# FORMULA: Bezier curve  B(t) = sum_i C(n,i) (1-t)^(n-i) t^i P_i
def bezier(points: List[Vec3], t: Float64) -> Vec3:
    var n = len(points) - 1
    var out = Vec3(0.0, 0.0, 0.0)
    for i in range(n + 1):
        var b = binomial(n, i)
        for _ in range(n - i):
            b *= (1.0 - t)
        for _ in range(i):
            b *= t
        out = out + points[i] * b
    return out


# FORMULA: quaternion slerp  sin((1-t)th)/sin(th) q1 + sin(t th)/sin(th) q2
def slerp(q1: Quat, q2: Quat, t: Float64) -> Quat:
    var b = q2
    var d = q1.dot(q2)
    if d < 0.0:
        b = Quat(-q2.w, -q2.x, -q2.y, -q2.z)
        d = -d
    if d > 0.9995:
        return Quat(
            lerp(q1.w, b.w, t), lerp(q1.x, b.x, t),
            lerp(q1.y, b.y, t), lerp(q1.z, b.z, t),
        ).normalized()
    var theta = acos(d)
    var st = sin(theta)
    var w1 = sin((1.0 - t) * theta) / st
    var w2 = sin(t * theta) / st
    return Quat(
        w1 * q1.w + w2 * b.w, w1 * q1.x + w2 * b.x,
        w1 * q1.y + w2 * b.y, w1 * q1.z + w2 * b.z,
    )


# FORMULA: skeletal skinning  v' = sum_i w_i M_i v   (weights sum to 1)
def skin_vertex(v: Vec3, bones: List[Mat4], weights: List[Float64]) -> Vec3:
    var out = Vec3(0.0, 0.0, 0.0)
    for i in range(len(bones)):
        out = out + transform_point(bones[i], v) * weights[i]
    return out
