from std.math import sqrt, exp, pow, sin, cos
from crystalfx.vec import Vec3, hadamard, rotate_y, transform_point
from crystalfx.constants import PI
from crystalfx.rng import Rng
from crystalfx.chem import Crystal
from crystalfx.optics import (
    lambert, reflect, phong, blinn_phong, schlick, r0_from_eta, refract, beer_lambert_rgb,
)


@fieldwise_init
struct Closest(Copyable, Movable):
    var dist: Float64
    var id: Int   # -1 = floor, otherwise atom index


def sky(d: Vec3) -> Vec3:
    var t = 0.5 * (d.y + 1.0)
    return Vec3(1.0, 1.0, 1.0) * (1.0 - t) + Vec3(0.45, 0.65, 1.0) * t


# Cosine-weighted hemisphere sample, pdf = cos(theta) / pi
def cosine_hemisphere(n: Vec3, mut rng: Rng) -> Vec3:
    var u1 = rng.next()
    var u2 = rng.next()
    var rad = sqrt(u1)
    var phi = 2.0 * PI * u2
    var up = Vec3(0.0, 1.0, 0.0)
    if abs(n.y) > 0.99:
        up = Vec3(1.0, 0.0, 0.0)
    var t = up.cross(n).normalized()
    var b = n.cross(t)
    return (t * (rad * cos(phi)) + b * (rad * sin(phi)) + n * sqrt(1.0 - u1)).normalized()


struct Scene(Movable):
    var centers: List[Vec3]
    var radii: List[Float64]
    var kinds: List[Int]      # 0 = Na+ (absorbing glass), 1 = Cl- (opaque)
    var floor_y: Float64
    var light: Vec3
    var glass_eta: Float64
    var glass_absorb: Vec3    # eps * c per channel (Beer-Lambert)

    def __init__(out self, floor_y: Float64, light: Vec3):
        self.centers = List[Vec3]()
        self.radii = List[Float64]()
        self.kinds = List[Int]()
        self.floor_y = floor_y
        self.light = light
        self.glass_eta = 1.5
        self.glass_absorb = Vec3(0.25, 0.9, 0.2)

    def load_crystal(mut self, c: Crystal):
        for i in range(len(c.positions)):
            self.centers.append(c.positions[i])
            self.radii.append(c.radii[i])
            self.kinds.append(c.kinds[i])

    # signed distance field: union of spheres + floor plane
    def sdf_id(self, p: Vec3) -> Closest:
        var best = p.y - self.floor_y
        var id = -1
        for i in range(len(self.centers)):
            var d = (p - self.centers[i]).length() - self.radii[i]
            if d < best:
                best = d
                id = i
        return Closest(best, id)

    def sdf(self, p: Vec3) -> Float64:
        return self.sdf_id(p).dist

    # FORMULA: SDF normal  n = grad f / |grad f|  (central finite differences)
    def normal(self, p: Vec3) -> Vec3:
        var h = 1.0e-4
        return Vec3(
            self.sdf(Vec3(p.x + h, p.y, p.z)) - self.sdf(Vec3(p.x - h, p.y, p.z)),
            self.sdf(Vec3(p.x, p.y + h, p.z)) - self.sdf(Vec3(p.x, p.y - h, p.z)),
            self.sdf(Vec3(p.x, p.y, p.z + h)) - self.sdf(Vec3(p.x, p.y, p.z - h)),
        ).normalized()

    # ray marching: step by |distance to nearest surface| (works inside glass too)
    def march(self, o: Vec3, d: Vec3) -> Float64:
        var t = 0.0
        for _ in range(200):
            var dist = abs(self.sdf(o + d * t))
            if dist < 1.0e-4:
                return t
            t += dist
            if t > 80.0:
                break
        return -1.0

    # FORMULA: rendering equation  Lo = Le + Int fr Li cos(theta) dw
    # Monte Carlo estimate  (1/N) sum fr Li cos / pdf,  fr = albedo/pi,  pdf = cos/pi
    def rendering_equation(self, p: Vec3, n: Vec3, albedo: Vec3, samples: Int, mut rng: Rng) -> Vec3:
        var le = Vec3(0.0, 0.0, 0.0)
        var acc = Vec3(0.0, 0.0, 0.0)
        var fr = albedo * (1.0 / PI)
        for _ in range(samples):
            var wi = cosine_hemisphere(n, rng)
            var cos_t = max(1.0e-6, n.dot(wi))
            var pdf = cos_t / PI
            var li = Vec3(0.0, 0.0, 0.0)
            if self.march(p + n * 2.0e-3, wi) < 0.0:
                li = sky(wi)
            acc = acc + hadamard(fr, li) * (cos_t / pdf)
        return le + acc * (1.0 / Float64(samples))

    def trace(self, o: Vec3, d: Vec3, depth: Int, samples: Int, mut rng: Rng) -> Vec3:
        var t = self.march(o, d)
        if t < 0.0:
            return sky(d)
        var p = o + d * t
        var hit = self.sdf_id(p)
        var n = self.normal(p)
        var inside = d.dot(n) > 0.0
        if inside:
            n = -n
        var view = -d

        # translucent Na+ : Fresnel + Snell refraction + Beer-Lambert absorption
        if hit.id >= 0 and self.kinds[hit.id] == 0:
            if depth <= 0:
                return sky(d) * 0.5
            var eta1 = 1.0
            var eta2 = self.glass_eta
            if inside:
                eta1 = self.glass_eta
                eta2 = 1.0
            var f = schlick(n.dot(view), r0_from_eta(eta1, eta2))
            var refl = self.trace(p + n * 2.0e-3, reflect(d, n), depth - 1, samples, rng)
            var rdir = refract(d, n, eta1 / eta2)
            var color = refl
            if rdir.length() > 0.5:
                var trans = self.trace(p - n * 2.0e-3, rdir, depth - 1, samples, rng)
                color = refl * f + trans * (1.0 - f)
            if inside:
                color = hadamard(color, beer_lambert_rgb(self.glass_absorb, t))
            return color

        # opaque: Cl- atoms and the floor
        var is_floor = hit.id < 0
        var albedo = Vec3(0.12, 0.85, 0.15)
        if is_floor:
            var chk = (Int(p.x / 4.0 + 1000.0) + Int(p.z / 4.0 + 1000.0)) % 2
            var g = 0.35 + 0.35 * Float64(chk)
            albedo = Vec3(g, g, g)

        var to_light = self.light - p
        var dl = to_light.length()
        var l = to_light.normalized()
        var shadow = 1.0
        var ts = self.march(p + n * 2.0e-3, l)
        if ts > 0.0 and ts < dl:
            shadow = 0.0

        var diff = lambert(n, l) * shadow
        var spec = 0.0
        if is_floor:
            spec = 0.2 * phong(n, l, view, 16.0) * shadow
        else:
            spec = blinn_phong(n, l, view, 64.0) * shadow * schlick(n.dot(view), 0.05) * 3.0
        var ambient = self.rendering_equation(p, n, albedo, samples, rng)
        return ambient * 0.7 + albedo * (0.8 * diff) + Vec3(1.0, 1.0, 1.0) * spec

    def render(self, w: Int, h: Int, cam_angle: Float64, samples: Int, mut rng: Rng) -> List[Float64]:
        var img = List[Float64](length=w * h * 3, fill=0.0)
        var cam = transform_point(rotate_y(cam_angle), Vec3(0.0, 7.0, 28.0))
        var fwd = (Vec3(0.0, 0.0, 0.0) - cam).normalized()
        var right = fwd.cross(Vec3(0.0, 1.0, 0.0)).normalized()
        var up = right.cross(fwd)
        var aspect = Float64(w) / Float64(h)
        var focal = 1.8
        for j in range(h):
            for i in range(w):
                var u = ((Float64(i) + 0.5) / Float64(w) - 0.5) * 2.0 * aspect
                var v = -((Float64(j) + 0.5) / Float64(h) - 0.5) * 2.0
                var d = (fwd * focal + right * u + up * v).normalized()
                var c = self.trace(cam, d, 3, samples, rng)
                var k = 3 * (j * w + i)
                img[k] = c.x
                img[k + 1] = c.y
                img[k + 2] = c.z
        return img^


def write_ppm(path: String, w: Int, h: Int, img: List[Float64]) raises:
    var s = String("P3\n") + String(w) + " " + String(h) + "\n255\n"
    for i in range(w * h * 3):
        var c = min(1.0, max(0.0, img[i]))
        s += String(Int(pow(c, 1.0 / 2.2) * 255.0)) + " "
        if i % 12 == 11:
            s += "\n"
    with open(path, "w") as f:
        f.write(s)
