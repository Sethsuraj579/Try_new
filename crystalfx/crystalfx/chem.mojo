from std.math import sqrt, exp, asin, acos
from crystalfx.vec import Vec3
from crystalfx.constants import GAS_R, NA_RADIUS, CL_RADIUS


struct Crystal(Movable):
    var positions: List[Vec3]
    var kinds: List[Int]   # 0 = Na+, 1 = Cl-
    var radii: List[Float64]

    def __init__(out self):
        self.positions = List[Vec3]()
        self.kinds = List[Int]()
        self.radii = List[Float64]()


# FORMULA: fractional -> Cartesian  r = f1 a1 + f2 a2 + f3 a3
def fractional_to_cartesian(f: Vec3, a1: Vec3, a2: Vec3, a3: Vec3) -> Vec3:
    return a1 * f.x + a2 * f.y + a3 * f.z


# Rock-salt (NaCl): fcc basis for Na+ and Cl-, repeated n x n x n cells
def build_rock_salt(n: Int, a: Float64) -> Crystal:
    var na = List[Float64](0.0, 0.0, 0.0,  0.5, 0.5, 0.0,  0.5, 0.0, 0.5,  0.0, 0.5, 0.5)
    var cl = List[Float64](0.5, 0.0, 0.0,  0.0, 0.5, 0.0,  0.0, 0.0, 0.5,  0.5, 0.5, 0.5)
    var a1 = Vec3(a, 0.0, 0.0)
    var a2 = Vec3(0.0, a, 0.0)
    var a3 = Vec3(0.0, 0.0, a)
    var half = Float64(n) * a / 2.0
    var shift = Vec3(half, half, half)
    var c = Crystal()
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for b in range(4):
                    var fn_ = Vec3(Float64(i) + na[3 * b], Float64(j) + na[3 * b + 1], Float64(k) + na[3 * b + 2])
                    c.positions.append(fractional_to_cartesian(fn_, a1, a2, a3) - shift)
                    c.kinds.append(0)
                    c.radii.append(NA_RADIUS)
                    var fc = Vec3(Float64(i) + cl[3 * b], Float64(j) + cl[3 * b + 1], Float64(k) + cl[3 * b + 2])
                    c.positions.append(fractional_to_cartesian(fc, a1, a2, a3) - shift)
                    c.kinds.append(1)
                    c.radii.append(CL_RADIUS)
    return c^


# FORMULA: cubic plane spacing  d = a / sqrt(h^2 + k^2 + l^2)
def d_spacing_cubic(a: Float64, h: Int, k: Int, l: Int) -> Float64:
    return a / sqrt(Float64(h * h + k * k + l * l))


# FORMULA: Bragg's law  n lambda = 2 d sin(theta)  -> theta (radians), -1 if no solution
def bragg_angle(order: Int, wavelength: Float64, d: Float64) -> Float64:
    var s = Float64(order) * wavelength / (2.0 * d)
    if s > 1.0:
        return -1.0
    return asin(s)


# FORMULA: Arrhenius  k = A exp(-Ea / (R T))   (Ea in J/mol)
def arrhenius(a_factor: Float64, ea: Float64, temp_k: Float64) -> Float64:
    return a_factor * exp(-ea / (GAS_R * temp_k))


# FORMULA: bond angle  theta = acos( (a-b).(c-b) / (|a-b||c-b|) )  at vertex b
def bond_angle(a: Vec3, b: Vec3, c: Vec3) -> Float64:
    var u = (a - b).normalized()
    var v = (c - b).normalized()
    return acos(u.dot(v))


# Coordination geometry: tetrahedral (109.47 deg) and octahedral (90 deg) ligand sites
def tetrahedral_ligands(center: Vec3, d: Float64) -> List[Vec3]:
    var out = List[Vec3]()
    out.append(center + Vec3(1.0, 1.0, 1.0).normalized() * d)
    out.append(center + Vec3(1.0, -1.0, -1.0).normalized() * d)
    out.append(center + Vec3(-1.0, 1.0, -1.0).normalized() * d)
    out.append(center + Vec3(-1.0, -1.0, 1.0).normalized() * d)
    return out^


def octahedral_ligands(center: Vec3, d: Float64) -> List[Vec3]:
    var out = List[Vec3]()
    out.append(center + Vec3(d, 0.0, 0.0))
    out.append(center + Vec3(-d, 0.0, 0.0))
    out.append(center + Vec3(0.0, d, 0.0))
    out.append(center + Vec3(0.0, -d, 0.0))
    out.append(center + Vec3(0.0, 0.0, d))
    out.append(center + Vec3(0.0, 0.0, -d))
    return out^
