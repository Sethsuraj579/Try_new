from std.math import pow
from crystalfx.vec import Vec3


struct Particle(Copyable, Movable):
    var pos: Vec3
    var vel: Vec3
    var mass: Float64
    var charge: Float64

    def __init__(out self, pos: Vec3, vel: Vec3, mass: Float64, charge: Float64):
        self.pos = pos
        self.vel = vel
        self.mass = mass
        self.charge = charge


@fieldwise_init
struct Spring(Copyable, Movable):
    var a: Int
    var b: Int
    var rest: Float64


# FORMULA: Newton's second law  F = m a  ->  a = F / m
def acceleration(force: Vec3, mass: Float64) -> Vec3:
    return force * (1.0 / mass)


# FORMULA: Lennard-Jones potential  V = 4 eps [(s/r)^12 - (s/r)^6]
def lj_potential(r: Float64, eps: Float64, sigma: Float64) -> Float64:
    var s6 = pow(sigma / r, 6.0)
    return 4.0 * eps * (s6 * s6 - s6)


# FORMULA: LJ force  F = -dV/dr = 24 eps (2 (s/r)^12 - (s/r)^6) / r   (positive = repulsive)
def lj_force_mag(r: Float64, eps: Float64, sigma: Float64) -> Float64:
    var s6 = pow(sigma / r, 6.0)
    return 24.0 * eps * (2.0 * s6 * s6 - s6) / r


# FORMULA: Coulomb's law  F = k q1 q2 / r^2   (positive = repulsive)
def coulomb_force_mag(r: Float64, q1: Float64, q2: Float64, k: Float64) -> Float64:
    return k * q1 * q2 / (r * r)


def coulomb_potential(r: Float64, q1: Float64, q2: Float64, k: Float64) -> Float64:
    return k * q1 * q2 / r


struct ForceField(Movable):
    var springs: List[Spring]
    var k_spring: Float64     # Hooke constant
    var damping: Float64      # damping coefficient c
    var eps: Float64          # LJ epsilon
    var sigma: Float64        # LJ sigma
    var k_coulomb: Float64
    var use_lj: Bool
    var use_coulomb: Bool

    def __init__(out self):
        self.springs = List[Spring]()
        self.k_spring = 0.0
        self.damping = 0.0
        self.eps = 1.0
        self.sigma = 1.0
        self.k_coulomb = 1.0
        self.use_lj = False
        self.use_coulomb = False

    def forces(self, ps: List[Particle]) -> List[Vec3]:
        var f = List[Vec3]()
        for _ in range(len(ps)):
            f.append(Vec3(0.0, 0.0, 0.0))

        # FORMULA: Hooke spring  F = -k x  with damping  -c v_rel
        for s in range(len(self.springs)):
            var ia = self.springs[s].a
            var ib = self.springs[s].b
            var d = ps[ib].pos - ps[ia].pos
            var len_ = d.length()
            var dir = d.normalized()
            var ext = len_ - self.springs[s].rest
            var rel_v = (ps[ib].vel - ps[ia].vel).dot(dir)
            var fa = dir * (self.k_spring * ext + self.damping * rel_v)
            f[ia] = f[ia] + fa
            f[ib] = f[ib] - fa

        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                var d = ps[i].pos - ps[j].pos
                var r = d.length()
                if r < 1.0e-9:
                    continue
                var rh = d * (1.0 / r)
                var mag = 0.0
                if self.use_lj:
                    mag += lj_force_mag(r, self.eps, self.sigma)
                if self.use_coulomb:
                    mag += coulomb_force_mag(r, ps[i].charge, ps[j].charge, self.k_coulomb)
                f[i] = f[i] + rh * mag
                f[j] = f[j] - rh * mag
        return f^

    def potential_energy(self, ps: List[Particle]) -> Float64:
        var e = 0.0
        for s in range(len(self.springs)):
            var ia = self.springs[s].a
            var ib = self.springs[s].b
            var x = (ps[ib].pos - ps[ia].pos).length() - self.springs[s].rest
            e += 0.5 * self.k_spring * x * x
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                var r = (ps[i].pos - ps[j].pos).length()
                if r < 1.0e-9:
                    continue
                if self.use_lj:
                    e += lj_potential(r, self.eps, self.sigma)
                if self.use_coulomb:
                    e += coulomb_potential(r, ps[i].charge, ps[j].charge, self.k_coulomb)
        return e


def kinetic_energy(ps: List[Particle]) -> Float64:
    var k = 0.0
    for i in range(len(ps)):
        k += 0.5 * ps[i].mass * ps[i].vel.dot(ps[i].vel)
    return k


# FORMULA: semi-implicit Euler  v += a dt ;  x += v dt
def euler_step(mut ps: List[Particle], ff: ForceField, dt: Float64):
    var f = ff.forces(ps)
    for i in range(len(ps)):
        var a = acceleration(f[i], ps[i].mass)
        ps[i].vel = ps[i].vel + a * dt
        ps[i].pos = ps[i].pos + ps[i].vel * dt


# FORMULA: velocity Verlet  v += a0 dt/2 ; x += v dt ; recompute a ; v += a1 dt/2
def velocity_verlet(mut ps: List[Particle], ff: ForceField, dt: Float64):
    var f0 = ff.forces(ps)
    for i in range(len(ps)):
        ps[i].vel = ps[i].vel + acceleration(f0[i], ps[i].mass) * (0.5 * dt)
        ps[i].pos = ps[i].pos + ps[i].vel * dt
    var f1 = ff.forces(ps)
    for i in range(len(ps)):
        ps[i].vel = ps[i].vel + acceleration(f1[i], ps[i].mass) * (0.5 * dt)
