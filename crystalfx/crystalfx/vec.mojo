from std.math import sqrt, sin, cos


@fieldwise_init
struct Vec3(Copyable, ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64

    def __add__(self, o: Vec3) -> Vec3:
        return Vec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: Vec3) -> Vec3:
        return Vec3(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, k: Float64) -> Vec3:
        return Vec3(self.x * k, self.y * k, self.z * k)

    def __neg__(self) -> Vec3:
        return Vec3(-self.x, -self.y, -self.z)

    # FORMULA: dot product  a.b = ax*bx + ay*by + az*bz = |a||b|cos(theta)
    def dot(self, o: Vec3) -> Float64:
        return self.x * o.x + self.y * o.y + self.z * o.z

    # FORMULA: cross product  a x b
    def cross(self, o: Vec3) -> Vec3:
        return Vec3(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )

    def length(self) -> Float64:
        return sqrt(self.dot(self))

    # FORMULA: normalization  v_hat = v / |v|
    def normalized(self) -> Vec3:
        var l = self.length()
        if l < 1.0e-12:
            return Vec3(0.0, 0.0, 0.0)
        return self * (1.0 / l)


def hadamard(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(a.x * b.x, a.y * b.y, a.z * b.z)


@fieldwise_init
struct Quat(Copyable, ImplicitlyCopyable, Movable):
    var w: Float64
    var x: Float64
    var y: Float64
    var z: Float64

    def dot(self, o: Quat) -> Float64:
        return self.w * o.w + self.x * o.x + self.y * o.y + self.z * o.z

    def normalized(self) -> Quat:
        var l = sqrt(self.dot(self))
        return Quat(self.w / l, self.x / l, self.y / l, self.z / l)

    def conjugate(self) -> Quat:
        return Quat(self.w, -self.x, -self.y, -self.z)

    def __mul__(self, o: Quat) -> Quat:
        return Quat(
            self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        )

    def rotate(self, v: Vec3) -> Vec3:
        var p = Quat(0.0, v.x, v.y, v.z)
        var r = self * p * self.conjugate()
        return Vec3(r.x, r.y, r.z)


def quat_axis_angle(axis: Vec3, angle: Float64) -> Quat:
    var a = axis.normalized()
    var s = sin(angle / 2.0)
    return Quat(cos(angle / 2.0), a.x * s, a.y * s, a.z * s)


struct Mat4(Copyable, Movable):
    var m: List[Float64]   # row-major 4x4

    def __init__(out self):
        self.m = List[Float64](length=16, fill=0.0)
        self.m[0] = 1.0
        self.m[5] = 1.0
        self.m[10] = 1.0
        self.m[15] = 1.0


# FORMULA: matrix product  C = A B
def mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    var out = Mat4()
    for i in range(4):
        for j in range(4):
            var s = 0.0
            for k in range(4):
                s += a.m[i * 4 + k] * b.m[k * 4 + j]
            out.m[i * 4 + j] = s
    return out^


def translate(t: Vec3) -> Mat4:
    var r = Mat4()
    r.m[3] = t.x
    r.m[7] = t.y
    r.m[11] = t.z
    return r^


def scale_mat(s: Vec3) -> Mat4:
    var r = Mat4()
    r.m[0] = s.x
    r.m[5] = s.y
    r.m[10] = s.z
    return r^


def rotate_y(a: Float64) -> Mat4:
    var r = Mat4()
    r.m[0] = cos(a)
    r.m[2] = sin(a)
    r.m[8] = -sin(a)
    r.m[10] = cos(a)
    return r^


def rotate_x(a: Float64) -> Mat4:
    var r = Mat4()
    r.m[5] = cos(a)
    r.m[6] = -sin(a)
    r.m[9] = sin(a)
    r.m[10] = cos(a)
    return r^


# FORMULA: transform  p' = M p   (homogeneous, with w divide)
def transform_point(m: Mat4, p: Vec3) -> Vec3:
    var x = m.m[0] * p.x + m.m[1] * p.y + m.m[2] * p.z + m.m[3]
    var y = m.m[4] * p.x + m.m[5] * p.y + m.m[6] * p.z + m.m[7]
    var z = m.m[8] * p.x + m.m[9] * p.y + m.m[10] * p.z + m.m[11]
    var w = m.m[12] * p.x + m.m[13] * p.y + m.m[14] * p.z + m.m[15]
    if abs(w) > 1.0e-12 and abs(w - 1.0) > 1.0e-12:
        return Vec3(x / w, y / w, z / w)
    return Vec3(x, y, z)
