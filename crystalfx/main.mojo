from std.collections import List
from std.math import sin, cos
from crystalfx.constants import PI, NACL_A, NA_RADIUS, CL_RADIUS
from crystalfx.vec import Vec3, Mat4, quat_axis_angle, mat4_mul, translate, rotate_y, transform_point
from crystalfx.geometry import ray_at, ray_sphere, project_perspective, barycentric, barycentric_interpolate
from crystalfx.optics import lambert, phong, blinn_phong, schlick, r0_from_eta, snell_angle, refract, beer_lambert
from crystalfx.animation import lerp, lerp_vec, smoothstep, bezier, slerp, skin_vertex
from crystalfx.physics import (
    Particle, Spring, ForceField, kinetic_energy, euler_step, velocity_verlet,
    lj_potential, lj_force_mag, coulomb_force_mag, acceleration,
)
from crystalfx.chem import (
    build_rock_salt, d_spacing_cubic, bragg_angle, arrhenius, bond_angle,
    tetrahedral_ligands, octahedral_ligands,
)
from crystalfx.nn import softmax, mse, attention, transformer_block
from crystalfx.rng import Rng
from crystalfx.training import train_classifier
from crystalfx.bridge import NeuralPotential, train_potential, fit_light_angle, render_loss, shading
from crystalfx.rendering import Scene, write_ppm


def section(title: String):
    print("\n== " + title + " ==")


def demo_geometry():
    section("1. Vectors & geometry")
    var a = Vec3(1.0, 2.0, 3.0)
    var b = Vec3(-2.0, 0.5, 1.0)
    print("dot:", a.dot(b), " |a|:", a.length())
    var c = a.cross(b)
    print("cross:", c.x, c.y, c.z, " a.(axb) =", a.dot(c))
    var m = mat4_mul(translate(Vec3(1.0, 0.0, 0.0)), rotate_y(PI / 2.0))
    var q = transform_point(m, Vec3(1.0, 0.0, 0.0))
    print("transform p\' = M p:", q.x, q.y, q.z)
    var t = ray_sphere(Vec3(0.0, 0.0, 5.0), Vec3(0.0, 0.0, -1.0), Vec3(0.0, 0.0, 0.0), 1.0)
    var hit = ray_at(Vec3(0.0, 0.0, 5.0), Vec3(0.0, 0.0, -1.0), t)
    print("ray-sphere t:", t, " hit z:", hit.z)
    var ps = project_perspective(Vec3(1.0, 1.0, 4.0), 2.0)
    print("perspective:", ps.x, ps.y)
    var w = barycentric(Vec3(0.25, 0.25, 0.0), Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0))
    var back = barycentric_interpolate(w, Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0))
    print("barycentric:", w.x, w.y, w.z, " reconstructed:", back.x, back.y)


def demo_optics():
    section("2. Lighting & optics")
    var n = Vec3(0.0, 1.0, 0.0)
    var l = Vec3(1.0, 1.0, 0.0).normalized()
    var v = Vec3(-1.0, 1.0, 0.0).normalized()
    print("lambert:", lambert(n, l), " phong:", phong(n, l, v, 32.0), " blinn:", blinn_phong(n, l, v, 32.0))
    var r0 = r0_from_eta(1.0, 1.5)
    print("R0 (air->glass):", r0, " schlick @60deg:", schlick(cos(PI / 3.0), r0))
    print("snell 30deg air->glass:", snell_angle(PI / 6.0, 1.0, 1.5), " rad")
    var rf = refract(Vec3(1.0, -1.0, 0.0).normalized(), n, 1.0 / 1.5)
    print("refracted dir:", rf.x, rf.y, rf.z)
    print("beer-lambert I(l=2):", beer_lambert(1.0, 0.9, 1.0, 2.0))


def demo_animation():
    section("3. Animation")
    print("lerp:", lerp(0.0, 10.0, 0.25), " smoothstep(0.5):", smoothstep(0.5))
    var pts = [
        Vec3(0.0, 0.0, 0.0),
        Vec3(1.0, 2.0, 0.0),
        Vec3(3.0, 2.0, 0.0),
        Vec3(4.0, 0.0, 0.0)
    ]
    var bz = bezier(pts, 0.5)
    print("bezier(0.5):", bz.x, bz.y)
    var qa = quat_axis_angle(Vec3(0.0, 1.0, 0.0), 0.0)
    var qb = quat_axis_angle(Vec3(0.0, 1.0, 0.0), PI / 2.0)
    var qm = slerp(qa, qb, 0.5)
    var rotated = qm.rotate(Vec3(1.0, 0.0, 0.0))
    print("slerp(0.5) rotates x-axis to:", rotated.x, rotated.y, rotated.z)
    var bones = List[Mat4]()
    bones.append(translate(Vec3(0.0, 1.0, 0.0)))
    bones.append(translate(Vec3(0.0, -1.0, 0.0)))
    var weights = [0.5, 0.5]
    var sk = skin_vertex(Vec3(1.0, 0.0, 0.0), bones, weights)
    print("skinned vertex:", sk.x, sk.y, sk.z)


def demo_physics():
    section("4. Physics (Newton, Hooke, LJ, Coulomb, Euler, Verlet)")
    print("a = F/m:", acceleration(Vec3(10.0, 0.0, 0.0), 2.0).x)
    print("LJ V(1.12):", lj_potential(1.12, 1.0, 1.0), " F(1.0):", lj_force_mag(1.0, 1.0, 1.0))
    print("Coulomb F:", coulomb_force_mag(2.0, 1.0, -1.0, 1.0))

    var ff = ForceField()
    ff.use_lj = True
    ff.use_coulomb = True
    ff.k_coulomb = 0.2
    ff.k_spring = 2.0
    ff.damping = 0.0
    ff.springs.append(Spring(0, 1, 1.2))
    var ps = List[Particle]()
    ps.append(Particle(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), 1.0, 1.0))
    ps.append(Particle(Vec3(1.5, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), 1.0, -1.0))
    var e0 = kinetic_energy(ps) + ff.potential_energy(ps)
    for _ in range(2000):
        velocity_verlet(ps, ff, 0.002)
    var e1 = kinetic_energy(ps) + ff.potential_energy(ps)
    print("Verlet energy drift:", e1 - e0, " (E0 =", e0, ")")

    var ps2 = List[Particle]()
    ps2.append(Particle(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), 1.0, 1.0))
    ps2.append(Particle(Vec3(1.5, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), 1.0, -1.0))
    for _ in range(2000):
        euler_step(ps2, ff, 0.002)
    var e2 = kinetic_energy(ps2) + ff.potential_energy(ps2)
    print("Euler energy drift:", e2 - e0)


def demo_chemistry():
    section("5. Inorganic chemistry")
    var d200 = d_spacing_cubic(NACL_A, 2, 0, 0)
    print("d(200):", d200, " A; Bragg angle (Cu Ka 1.5406 A):", bragg_angle(1, 1.5406, d200), " rad")
    print("Na+ + Cl- radii =", NA_RADIUS + CL_RADIUS, " vs a/2 =", NACL_A / 2.0)
    print("Arrhenius k(300K), Ea=50 kJ/mol:", arrhenius(1.0e13, 50000.0, 300.0))
    var tet = tetrahedral_ligands(Vec3(0.0, 0.0, 0.0), 1.0)
    var oct = octahedral_ligands(Vec3(0.0, 0.0, 0.0), 1.0)
    print("tetrahedral angle (deg):", bond_angle(tet[0], Vec3(0.0, 0.0, 0.0), tet[1]) * 180.0 / PI)
    print("octahedral angle (deg):", bond_angle(oct[0], Vec3(0.0, 0.0, 0.0), oct[2]) * 180.0 / PI)


def demo_ai(mut rng: Rng) raises:
    section("6. Neural networks (softmax, CE, MSE, backprop, SGD)")
    print("softmax:", softmax([1.0, 2.0, 3.0])[2])
    print("MSE:", mse([1.0, 2.0], [1.5, 1.0]))
    print("classifier accuracy:", train_classifier(rng, 60, 0.1))

    section("7. Attention + LayerNorm")
    var x = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]   # 3 tokens, d = 2
    var att = attention(x, x, x, 3, 2)
    print("attention out[0]:", att[0], att[1])
    var blk = transformer_block(x, 3, 2)
    print("block out[0]:", blk[0], blk[1])

    section("8. Neural potential, F = -dE/dr, L_total = L_data + lambda L_phys")
    var net = NeuralPotential(12, rng)
    var loss = train_potential(net, 3000, 0.01, 0.01)
    print("final L_total:", loss)
    print("E(1.12) net:", net.energy(1.12), " LJ:", lj_potential(1.12, 1.0, 1.0))
    print("F(1.5) net:", net.force(1.5), " LJ:", lj_force_mag(1.5, 1.0, 1.0))

    section("9. Differentiable rendering (fit light angle)")
    var normals = List[Vec3]()
    var target = List[Float64]()
    for i in range(30):
        var a = Float64(i) / 30.0 * PI
        var nn_ = Vec3(0.0, sin(a), cos(a) * 0.9 + 0.1).normalized()
        normals.append(nn_)
        target.append(shading(nn_, 0.9))
    var th = fit_light_angle(normals, target, 0.2, 0.05, 400)
    print("recovered light angle:", th, " (true 0.9), loss:", render_loss(normals, target, th))


def demo_render(mut rng: Rng) raises:
    section("10. Render the NaCl crystal")
    var crystal = build_rock_salt(2, NACL_A)
    print("ions:", len(crystal.positions))
    var scene = Scene(-9.0, Vec3(14.0, 22.0, 16.0))
    scene.load_crystal(crystal)
    var w = 120
    var h = 90
    var img = scene.render(w, h, 0.6, 4, rng)
    write_ppm("nacl_render.ppm", w, h, img)
    print("wrote nacl_render.ppm")


def main() raises:
    var rng = Rng(2026)
    demo_geometry()
    demo_optics()
    demo_animation()
    demo_physics()
    demo_chemistry()
    demo_ai(rng)
    demo_render(rng)
