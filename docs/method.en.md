# How it works and how to tune it

[日本語](method.ja.md) ｜ [English](method.en.md) ｜ [简体中文](method.zh.md)

## 1. What is computed

The object is divided into small hexahedra. Each one turns its deformation into forces, the forces are divided by mass, and velocity and position move forward. One 1/60 s frame is cut into roughly a hundred to over a thousand steps, so no system of equations has to be solved.

1. **Inside**: the deformation gradient F is evaluated at 8 points per hexahedron. The energy is below. F:F is the sum of the squared components of F, J is the volume ratio and J̄ its mean over the element.

   ```
   ψ = μ/2 (F:F − 3) − μ (J − 1) + (λ − λₛ)/2 (J̄ − 1)² + λₛ/2 (J − 1)²
   ```

   The coefficients are μ = E / (2(1 + nu)), λ = μ / (1 − 2·nu) and λₛ = c·μ. This λ is the first Lamé parameter of the textbooks plus μ.

   Volume change is mostly controlled through the element mean, because controlling every point separately makes the object artificially stiff. The last term stops corners from collapsing, which the mean cannot see.
2. **Viscosity**: a braking force proportional to the rate of deformation (`eta`).
3. **Skin**: a triangle membrane. It is weak in compression and stiffens sharply when stretched beyond `lock`.
4. **Anchors**: springs to points on the base. They slide sideways up to `slip_limit`, then hold firmly.
5. **Contact**: pushes back in proportion to the overlap, plus friction.
6. **Time stepping**: velocity first, then position (symplectic Euler).

## 2. The time step

Steps that are too large make the simulation blow up. `Sim` uses power iteration to estimate the fastest vibration, as its squared angular frequency ω², and the strongest damping D. It then chooses the step from `ω²·dt² + 2·D·dt < 4`, with a safety margin. Without any damping the step is made smaller still, so that the energy stays accurate.

A slow simulation usually has one of these:

- a small, flattened element
- a large `eta`
- contact or anchor springs that are too stiff

Cloth is the exception: instead of shortening the step, the engine adds mass to vertices that are too light (see "The cloth is too heavy" in section 3).

If very light nodes force small steps, set `mass_floor` (kg) on the `SoftBody`. Only those nodes are raised to the minimum mass.

## 3. Tuning

**Elements invert under a hard push**
`min_J` of 0 or less means inversion. First raise `Material.c`: 5, then 30, then 100. Next, use smaller steps with `rebuild(dt)`. Also check that the collider does not go so deep that only a thin layer is left above the base.

**The motion looks weightless**
Raise the density `rho` or lower `E` instead of raising `eta`. The motion becomes heavier and slower.

**It sags too much**
Raising `E` also makes it feel harder to the touch. The fibres of `NetSim` act only when stretched, so they support the object while the touch stays almost the same. In `examples/fibres.py`, setting `net` to 4 kPa reduces the sag from 73 mm to 46 mm, while the force for pressing in 10 mm stays at 0.17 N.

**The border between moving and fixed parts is visible**
A hard cut looks like a crease. Make the soft region larger than you think you need, and reduce the allowed slip gradually towards its edge (`SoftBody.anchor_slip`, a factor from 0 to 1 per anchor).

**Volume is lost**
Do not choose `nu` directly; use `.5 - E/(6*K)`. K then stays the same when you change `E`, so you compare stiffness alone.

**Self-contact suddenly becomes slow**
When the list of nearby points overflows, or points move far before the next search, every point is tested against every other. Adjust `near` (points remembered), `renew` (interval between searches) and `self_dist` when you create the `Sim`; changing them later has no effect. Give surfaces that should collide different numbers in `surf_part`. Points with the same number never collide.

**It breaks at once (nan)**
If the base starts in any pose other than `IDENTITY`, place the object with `settle(pose)` first. Calling `frame()` straight away makes the body jump within 1/60 s. Cloth is placed along with it, but falls while the object settles. To show the fall itself, lift the cloth back up afterwards with `sim.wear.place()` (`sim.wear` is the cloth), as in `examples/cloth.py`.

**The cloth is too heavy**
On their own, the small triangles of cloth would need far smaller steps than the object inside. To avoid that, the engine adds mass to vertices that are too light. `report()["cloth"]["mass_added"]` shows how much (0.2 means 20% heavier). If it is too much, use smaller steps with `rebuild(dt)` or lower the `E` of the cloth.

**It looks wrong and you cannot tell why**
Draw a cross-section. What looks like a wrinkle in the skin from the front may turn out to be a step in the material below it that did not move.

## 4. Using your own shape

`shapes/build.py` builds hexahedral meshes from signed distance functions: formulas that return the distance to a surface, negative inside and positive outside. `dome()` is the shortest example. Leave at least one free cell between the shape and the bounds `lo` and `hi`.

- `skin`: the outer surface (called `out` in `dome()`)
- `keep`: the region to simulate, without the inside of the base
- `wall`: the surface of the base, where the anchors are placed

Meshes from other tools work too. Fill the arrays of `SoftBody` in `yawaraka/body.py`. Corner order is `i + 2j + 4k`, where i, j and k are 0 or 1 along x, y and z (right-handed), and lengths are in metres. Compared with the common order that goes around the bottom face and then the top face, corners 2 and 3 are swapped, and so are 6 and 7.

## 5. Conventions

- A pose is seven numbers: position x, y, z, then a quaternion in the order x, y, z, w
- Lengths are in metres, forces in N, stiffness in Pa. Gravity acts along −y
- Size of a `Collider`: half extents (x, y, z) for a box, the radius for a sphere, (radius, half length of the straight part) for a capsule. A capsule lies along its own y axis; a plane is solid below its own y = 0
- A collider with a `force_limit` never pushes harder than that, so it may not reach the place it was sent to. `collider_poses()` returns its actual pose
- `report()["contacts"][name]["force_N"]` is the force from the soft object. Forces from cloth are not included
- `save_state()` keeps positions, velocities and time, but not settings such as stiffness
