from std.math import tanh, sin, cos
from crystalfx.vec import Vec3
from crystalfx.rng import Rng
from crystalfx.nn import adamw_update
from crystalfx.physics import lj_potential, lj_force_mag


# Neural interatomic potential  E(r) = sum_h v_h tanh(w_h r + b_h) + c
#   FORMULA: force from energy  F = -dE/dr
#   FORMULA: physics-informed loss  L_total = L_data + lambda L_physics
struct NeuralPotential(Movable):
    var H: Int
    var p: List[Float64]   # [v(H) | w(H) | b(H) | c]
    var g: List[Float64]
    var m: List[Float64]
    var s: List[Float64]
    var t: Int

    def __init__(out self, H: Int, mut rng: Rng):
        self.H = H
        var n = 3 * H + 1
        self.p = List[Float64](length=n, fill=0.0)
        self.g = List[Float64](length=n, fill=0.0)
        self.m = List[Float64](length=n, fill=0.0)
        self.s = List[Float64](length=n, fill=0.0)
        self.t = 0
        for i in range(3 * H):
            self.p[i] = (rng.next() * 2.0 - 1.0) * 0.5

    def energy(self, r: Float64) -> Float64:
        var e = self.p[3 * self.H]
        for h in range(self.H):
            e += self.p[h] * tanh(self.p[self.H + h] * r + self.p[2 * self.H + h])
        return e

    def d_energy_dr(self, r: Float64) -> Float64:
        var d = 0.0
        for h in range(self.H):
            var th = tanh(self.p[self.H + h] * r + self.p[2 * self.H + h])
            d += self.p[h] * self.p[self.H + h] * (1.0 - th * th)
        return d

    def force(self, r: Float64) -> Float64:
        return -self.d_energy_dr(r)

    # adds the gradient of  L = (E - E_ref)^2 + lam (F - F_ref)^2  for one sample, returns the loss
    def accumulate(mut self, r: Float64, e_ref: Float64, f_ref: Float64, lam: Float64, scale: Float64) -> Float64:
        var e = self.energy(r)
        var f = self.force(r)
        var res_e = e - e_ref
        var res_f = f - f_ref
        for h in range(self.H):
            var v = self.p[h]
            var w = self.p[self.H + h]
            var b = self.p[2 * self.H + h]
            var th = tanh(w * r + b)
            var sh = 1.0 - th * th
            var dsdz = -2.0 * th * sh
            # data term: dE/dtheta
            self.g[h] += scale * 2.0 * res_e * th
            self.g[self.H + h] += scale * 2.0 * res_e * v * sh * r
            self.g[2 * self.H + h] += scale * 2.0 * res_e * v * sh
            # physics term: F = -D, D = dE/dr  ->  dL/dtheta = 2 res_f * (-dD/dtheta)
            var dD_dv = w * sh
            var dD_dw = v * sh + v * w * dsdz * r
            var dD_db = v * w * dsdz
            self.g[h] += scale * lam * 2.0 * res_f * (-dD_dv)
            self.g[self.H + h] += scale * lam * 2.0 * res_f * (-dD_dw)
            self.g[2 * self.H + h] += scale * lam * 2.0 * res_f * (-dD_db)
        self.g[3 * self.H] += scale * 2.0 * res_e
        return res_e * res_e + lam * res_f * res_f

    def zero_grad(mut self):
        for i in range(len(self.g)):
            self.g[i] = 0.0

    def adamw_step(mut self, lr: Float64, wd: Float64):
        self.t += 1
        adamw_update(self.p, self.g, self.m, self.s, self.t, lr, 0.9, 0.999, 1.0e-8, wd)


def train_potential(mut net: NeuralPotential, epochs: Int, lam: Float64, lr: Float64) -> Float64:
    var n_pts = 40
    var last = 0.0
    for ep in range(epochs):
        net.zero_grad()
        var total = 0.0
        for i in range(n_pts):
            var r = 1.0 + 1.5 * Float64(i) / Float64(n_pts - 1)
            total += net.accumulate(r, lj_potential(r, 1.0, 1.0), lj_force_mag(r, 1.0, 1.0), lam, 1.0 / Float64(n_pts))
        net.adamw_step(lr, 1.0e-4)
        last = total / Float64(n_pts)
    return last


# FORMULA: differentiable rendering  L(theta) = sum (I(theta) - I_target)^2,
#   I(theta) = max(0, n . l(theta)),  l = (0, sin theta, cos theta),  dI/dtheta by the chain rule
def shading(n: Vec3, theta: Float64) -> Float64:
    return max(0.0, n.dot(Vec3(0.0, sin(theta), cos(theta))))


def render_loss(normals: List[Vec3], target: List[Float64], theta: Float64) -> Float64:
    var l = 0.0
    for i in range(len(normals)):
        var d = shading(normals[i], theta) - target[i]
        l += d * d
    return l


def render_loss_grad(normals: List[Vec3], target: List[Float64], theta: Float64) -> Float64:
    var g = 0.0
    var dl = Vec3(0.0, cos(theta), -sin(theta))
    for i in range(len(normals)):
        var ndl = normals[i].dot(Vec3(0.0, sin(theta), cos(theta)))
        if ndl > 0.0:
            g += 2.0 * (ndl - target[i]) * normals[i].dot(dl)
    return g


def fit_light_angle(normals: List[Vec3], target: List[Float64], theta0: Float64, lr: Float64, iters: Int) -> Float64:
    var theta = theta0
    for _ in range(iters):
        theta -= lr * render_loss_grad(normals, target, theta)
    return theta
