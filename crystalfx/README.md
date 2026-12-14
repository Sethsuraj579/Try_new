# crystalfx - math, physics, chemistry and AI in Mojo

Run from the project root: `mojo main.mojo` (Mojo 1.2.0 or newer; the package requirement is declared in `pyproject.toml`).

## Layout
crystalfx/constants.mojo  constants (pi, gas constant, ionic radii, NaCl lattice constant)
crystalfx/rng.mojo        random numbers
crystalfx/vec.mojo        Vec3, Quat, Mat4
crystalfx/geometry.mojo   rays, projection, barycentric
crystalfx/optics.mojo     shading, Fresnel, Snell, Beer-Lambert
crystalfx/animation.mojo  interpolation, easing, Bezier, slerp, skinning
crystalfx/physics.mojo    forces and integrators
crystalfx/chem.mojo       crystal lattice, Bragg, Arrhenius, coordination geometry
crystalfx/rendering.mojo  SDF scene, ray marching, rendering equation, renderer
crystalfx/nn.mojo         layers, losses, optimizers, attention, layer norm
crystalfx/training.mojo   classifier training loop
crystalfx/bridge.mojo     neural potential (F = -dE/dr), physics-informed loss, differentiable rendering
main.mojo                 demos for every section, plus the NaCl render

## Formula index (search for "FORMULA:" in the source)
| # | Formula | File / function |
|---|---|---|
| 1 | Dot product | vec.mojo Vec3.dot |
| 2 | Cross product | vec.mojo Vec3.cross |
| 3 | Normalization | vec.mojo Vec3.normalized |
| 4 | Ray p(t)=o+td | geometry.mojo ray_at |
| 5 | Ray-sphere quadratic | geometry.mojo ray_sphere |
| 6 | Transform p'=Mp, matrix product | vec.mojo transform_point, mat4_mul |
| 7 | Perspective projection | geometry.mojo project_perspective |
| 8 | Barycentric coordinates and interpolation | geometry.mojo barycentric, barycentric_interpolate |
| 9 | Rendering equation | rendering.mojo Scene.rendering_equation |
| 10 | Monte Carlo estimator (cosine pdf) | rendering.mojo Scene.rendering_equation, cosine_hemisphere |
| 11 | Lambert diffuse | optics.mojo lambert |
| 12 | Phong specular | optics.mojo phong |
| 13 | Blinn specular | optics.mojo blinn_phong |
| 14 | Fresnel-Schlick, R0 | optics.mojo schlick, r0_from_eta |
| 15 | SDF normal = gradient | rendering.mojo Scene.normal |
| 16 | Beer-Lambert | optics.mojo beer_lambert, beer_lambert_rgb |
| 17 | Snell's law | optics.mojo snell_angle, refract |
| 18 | Linear interpolation | animation.mojo lerp, lerp_vec |
| 19 | Smoothstep easing | animation.mojo smoothstep |
| 20 | Bezier curve | animation.mojo bezier |
| 21 | Quaternion slerp | animation.mojo slerp |
| 22 | Skeletal skinning | animation.mojo skin_vertex |
| 23 | Newton's second law | physics.mojo acceleration |
| 24 | Euler integration | physics.mojo euler_step |
| 25 | Velocity Verlet | physics.mojo velocity_verlet |
| 26 | Hooke spring with damping | physics.mojo ForceField.forces |
| 27 | Lennard-Jones potential and force | physics.mojo lj_potential, lj_force_mag |
| 28 | Coulomb's law | physics.mojo coulomb_force_mag, coulomb_potential |
| 29 | Fractional to Cartesian lattice | chem.mojo fractional_to_cartesian |
| 30 | Bragg's law, plane spacing | chem.mojo bragg_angle, d_spacing_cubic |
| 31 | Arrhenius | chem.mojo arrhenius |
| 32 | Bond angle | chem.mojo bond_angle |
| 33 | Neuron y=sigma(Wx+b), sigmoid | nn.mojo Dense.forward, sigmoid |
| 34 | Softmax | nn.mojo softmax |
| 35 | Cross-entropy | nn.mojo cross_entropy |
| 36 | Mean squared error | nn.mojo mse |
| 37 | Backpropagation (chain rule) | nn.mojo Dense.backward |
| 38 | Gradient descent | nn.mojo sgd_update |
| 39 | Adam / AdamW | nn.mojo adamw_update |
| 40 | Scaled dot-product attention | nn.mojo attention |
| 41 | Layer norm | nn.mojo layer_norm |
| 42 | F = -grad E | bridge.mojo NeuralPotential.force |
| 43 | Physics-informed loss | bridge.mojo NeuralPotential.accumulate |
| 44 | Differentiable rendering loss | bridge.mojo render_loss, render_loss_grad, fit_light_angle |

## Known simplifications
- The transformer block uses identity projections and is not trained.
- Neural potential and differentiable shading use hand-derived gradients, not automatic differentiation.
- The renderer runs on the CPU.
