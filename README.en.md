# RRMA_yawaraka

**Soft-body FEM for anime characters, on the GPU**

Bounce it, press it, squash it: physics for a character's chest.

A Python library that computes how an anime character's chest and clothes move and deform, with the finite element method (FEM), every frame. In short, it is a **breast jiggle simulator**.

![A dropped ball, a twisted ball and a ball pressed by glass](docs/img/banner.png)

Give it the position and rotation of the rib cage every frame, and it gives back the points of the chest surface and the forces from hands or plates. The motion is not keyframed: you set stiffness, weight and skin tension as numbers, and the computation does the rest. The picture shows three cases: dropped, twisted, pressed by glass (orange is stretched skin, green is where the glass touches; drawn with three.js).

[日本語](README.md) · [简体中文](README.zh.md) · [How it works and tuning tips](docs/method.en.md) · [References](docs/references.md)

- **Sway**: running, bouncing and twisting. The base stays on the rib cage, the front lags behind and then settles
- **Press, push together, lift**: hands, arms (rods), balls, plates and floors, with friction. Where it is pressed it dents, and the rest bulges
- **Hold in with clothes**: stretchy bands (tube tops, straps) and draped cloth (shirts)
- **Set by numbers**: stiffness, resistance to volume change, weight, damping, skin tension, sliding at the base
- **Tested**: passes all 24 tests that have a pass mark, including comparisons with theory

> **This is a test release (0.1.0). It needs an NVIDIA GPU** (it does not run on the CPU).
> No character models are included. The included shapes are simple: balls, mounds, a bulge on a round base.
> The comparisons are with mechanics theory, **not with measurements of real bodies**. It is meant for animation and CG.

## Installation

| Needs | |
|---|---|
| Python | 3.10 or later |
| GPU | An NVIDIA GPU with CUDA |
| Warp | 1.19 or later, below 2 (installed by `pip`) |
| Other | NumPy, SciPy. Pillow only to draw the example pictures |

Tested only on Windows 11, Python 3.10.11, Warp 1.19.0 and an RTX 5090 (driver 610.88).

```bash
git clone https://github.com/jotarozaku-jpg/RRMA_yawaraka.git
cd RRMA_yawaraka
pip install -e ".[pictures]"
```

For the library alone, `pip install git+https://github.com/jotarozaku-jpg/RRMA_yawaraka.git` also works (without the examples and tests). The import names are `yawaraka` and `shapes`.

To check the installation:

```bash
python tests/gpu.py        # prints cuda:0 OK when the GPU can be used
python tests/run_all.py    # the 24 tests; about 24 s on an RTX 5090
```

The first run builds the GPU code, so it takes a little longer. If it stops with a warning about the cache folder, see [Troubleshooting](#troubleshooting).

## First run

```bash
python examples/chest.py    # moves a rib cage like a run and measures the chest sway (see "Using it on a character's chest")
python examples/press.py    # presses a ball into a mound and measures force and dent
```

`press.py` presses a ball into a soft mound and lets go.

```
   time    force    dent   volume  min J
  0.50 s   3.25 N  37.0 mm   99.90 %  0.771      <- pressing (force, dent, volume)
  1.00 s   3.55 N  40.7 mm   99.89 %  0.770
  1.50 s   0.00 N   0.0 mm  100.00 %  0.958      <- after letting go
```

The picture is saved to `out/press.png` (add `--no-pictures` to skip it). Darker colours have moved further from the shape just after it was placed.

![Pressing a ball into a soft mound and letting go](docs/img/press.png)

| Example | What it does |
|---|---|
| `examples/chest.py` | Moves a bulge on a rib cage like a run (see "Using it on a character's chest") |
| `examples/press.py` | Presses a ball into a mound and lets go |
| `examples/stiffness.py` | Squeezes the same ball at different stiffnesses |
| `examples/fibres.py` | Hangs a mound upside down, with and without supporting fibres |
| `examples/cloth.py` | Drops cloth onto a mound |

## Using it on a character's chest

```
character's rib cage bone ──(position and rotation, every frame)──▶ Sim ◀── hands, arms, floor, clothes
                                                                  │
                          chest surface points (world frame), forces, volume, element squash
                                                                  │
                                      copy onto the character's mesh (your side)
```

`examples/chest.py` tries this flow without a character. `dome()` (a bulge on a round base) stands in for the chest; the rib cage goes up and down like a run, with a little twist.

```python
import numpy as np
from scipy.spatial.transform import Rotation
from shapes.build import dome
from yawaraka.sim import Sim, Material, Skin, Anchor

E, K = 1600., 150e3                                   # stiffness of the inside, resistance to volume change (Pa)
sim = Sim(
    dome().soft(),                                    # a bulge standing in for the chest; front is +z, up is +y
    [Material(E, .5 - E/(6*K), rho=1000., eta=20., c=30.)],
    Skin(.0015, 20e3, eta=60., lock=.12, lock_k=60.), # 1.5 mm skin; beyond 12 % stretch it gets much stiffer
    Anchor(2e7, 2e7),                                 # holds the base to the rib cage
    fps=60,
)

def to_rib_cage(points, pose):                        # world frame -> the rib cage's own frame
    return Rotation.from_quat(pose[3:]).inv().apply(points - pose[:3])

from examples.chest import rib_cage                   # the example's rib cage motion; use the chest bone's poses for a character
poses = [rib_cage(i/60) for i in range(181)]          # [x, y, z, qx, qy, qz, qw], one per frame (3 s)
sim.settle(poses[0])                                  # place it at the first pose and let it settle under gravity
rest = to_rib_cage(sim.surface(), poses[0])           # the settled shape (the reference for the sway)

for a, b in zip(poses, poses[1:]):
    sim.frame(a, b)                                   # from a to b: 1/60 s
    moved = to_rib_cage(sim.surface(), b) - rest      # sway seen from the rib cage (m)
```

Running `python examples/chest.py` prints the motion of the tip like this (excerpt).

```
  time   rib cage   tip against the rib cage (up, side, front)
 1.20 s   +17.1 mm     +3.6   -0.5   +2.3 mm
 1.25 s   +25.0 mm     +9.9   -0.5   +2.1 mm      <- rib cage at its highest
 1.30 s   +17.1 mm    +17.4   -1.0   +2.8 mm      <- the tip follows later
 1.35 s    -1.6 mm    +16.7   -2.0   +2.8 mm
 1.40 s   -19.3 mm     -0.8   -2.5   +0.0 mm
while running: the tip moves 29.3 mm up and down, 5.7 mm to the side, 7.4 mm back and forth
after stopping: within 0.5 mm of the rest shape 0.20 s later.  lowest min J 0.515 (above 0 = no element turned inside out)
```

The rib cage moves 50 mm up and down (2.6 steps per second). Seen from the rib cage, the tip sways 29 mm up and down, and 0.20 s after stopping it is, for the first time, within 0.5 mm in every direction.

### Input

`sim.frame(a, b, [collider a …], [collider b …])` advances one frame. `frame()` itself returns nothing; read the results afterwards (see "Output").

| Value | Meaning |
|---|---|
| `a`, `b` | Rib cage pose at the start and end of the frame, in the **world frame**: `[x, y, z, qx, qy, qz, qw]` (metres and a quaternion). y is up; gravity points to −y |
| Collider poses | Same order and number as `Sim(colliders=…)`, written the same way |
| `fps` | Set with `Sim(fps=60)`. One `frame()` is `1/fps` seconds; inside, it is split into much finer steps |

- First call `sim.settle(first pose)` to place the shape and let it settle under gravity. With colliders, use `sim.settle(first pose, [first collider poses …])`. If the first pose is not `IDENTITY` (origin, no rotation) and you call `frame()` straight away, the pose jumps within one frame and the body can break
- Between frames, the position is smoothed so that it keeps the previous frame's speed, and the rotation turns smoothly within the frame. Smooth noisy motion capture first
- Build the shape in the rib cage bone's own frame. In `dome()`, +x is left, +y is up and +z is front. If the character's chest bone has a different origin or orientation, apply that offset to the pose before passing it

### Output

| Call | Contents |
|---|---|
| `sim.surface()` | Surface points in the **world frame** (m). For the sway seen from the rib cage, convert with `to_rib_cage()` above |
| `sim.body.surf_tri` | Triangles for drawing the surface |
| `sim.report()['contacts'][name]['force_N']` | Force with which the soft body pushes back on that collider, `[Fx, Fy, Fz]` (world frame, N). Take `np.linalg.norm(…)` for its size. Forces from cloth are not included |
| `sim.report()['contacts'][name]['max_indent_mm']` | Largest distance that touching points have moved, in the pressing direction, from the undeformed shape (carried along with the rib cage), in mm. 0 once it lets go |
| `sim.report()['contacts'][name]['max_depth_mm']` | How far the surface has sunk into the collider (mm) |
| `sim.report()['volume_m3']` | Volume from the surface (m³). Use it with closed shapes |
| `sim.report()['min_J']` | Smallest volume ratio of the elements. 1 is unchanged. **0 or below means fully squashed or turned inside out**, and that result cannot be used |
| `sim.report()['nan']` | `True` when the computation has broken down |

### Copying onto the character's mesh

This repository covers the computation only. **It does not read VRM or FBX, take bone animation out of a file, or connect to Blender or Unity.**

- Take the rib cage pose from the character's chest bone, frame by frame, and write it as above
- To move a finer display mesh that is separate from the simulation mesh, `shapes.build.disp(grid, vertices, faces)` ties each display vertex to a cell of the mesh. With the returned `cell` (cell number) and `w` (weights of the cell's 8 corners), compute the positions every frame from `sim.nodes()` (the mesh points in the world frame). Vertices with `cell` −1 are outside the mesh; move them with the rib cage
- If the character's rest pose already sags under gravity, use the shape after `settle()` as the reference and add only the change from it (so that gravity is not applied twice)

## Building the chest shape

Shapes are written as a function that is negative inside and positive outside (a signed distance function). The model for a shape on a rib cage is `dome()` in `shapes/build.py`; below is a resized version of it.

| You decide | Meaning |
|---|---|
| Outer surface (`skin`) | The outside of the chest |
| Region to compute (`keep`) | What is soft. Leave out the inside of the rib cage |
| Base surface (`wall`) | The rib cage surface. The attachment points are made here |
| Bounds (`lo`, `hi`) and cell size (`h`) | Leave at least one cell of margin around the shape. Start with `h` of about 6 to 10 mm |

```python
import numpy as np
from shapes.build import Hexes, join, nets, ellipsoid

h = .006                                                                  # cell size (m)
R = .165                                                                  # the rib cage as an upright cylinder of radius 165 mm
rib = lambda p: np.sqrt(p[:, 0]**2 + (p[:, 2] + R)**2 + 1e-12) - R       # rib cage surface (front is +z)
chest = lambda p: ellipsoid(p, [0, -.005, .024], [.068, .062, .064])     # outer chest shape: centre and x, y, z radii (m)
grid = Hexes(chest, lambda p: -rib(p) - .7*h, [-.09, -.09, -.05], [.09, .09, .11], h)
body = join(grid, chest, rib,                                             # makes attachment points on the rib cage surface
            nets(lambda p: np.maximum(rib(p), np.abs(p[:, 1]) - .085), [-.1, -.1, -.06], [.1, .1, .02], h, 4)).soft()
# pass body to Sim(…) instead of dome().soft() in the example above (4,984 cells, 375 attachment points)
```

- Without the base surface (`wall`) and the base mesh, no attachment points are made and the shape is free: it is not held to the rib cage and falls under gravity
- If both breasts are written as one function, a part that is not connected can disappear. Connect them through the cleavage, or use a separate `Sim` for each side
- For the two breasts to touch each other, put both in the same `Sim`, set `Sim(self_dist=…)`, and pass `join(…, part=…)` a function that returns a left or right number for each surface point
- Hexahedral meshes made with other tools also work: put the arrays into `SoftBody` in `yawaraka/body.py` (the node order is in chapter 4 of [How it works](docs/method.en.md))

## Parameters

### Values to start with (a character's chest)

These are the values used for the chest of a separately built anime-proportion torso (not included in this repository). Adjust them to your own shape.

```python
from yawaraka.sim import Sim, Material, Skin, Anchor

E, K = 1600., 150e3
inside = Material(E, nu=.5 - E/(6*K), rho=1000., eta=20.,
                  fiber_k=3e3, fiber_l0=1.10, fiber_beta=10.)          # fibres work only when the mesh has directions
skin   = Skin(.0015, 20e3, eta=60., lock=.12, lock_k=60.)
held   = Anchor(2e7, 2e7)                                              # holds the base
slides = Anchor(2e7, 2e7, slip_limit=.025, slip_k=2.5e4, slip_eta=600.)   # lets the base slide about 25 mm

sim = Sim(body, [inside], skin, held, fps=60)                          # body is the shape built above
```

Here `c` is the default 5. For strong pressing, raise it to 30 as in the example above.

| Where | Value | Purpose |
|---|---|---|
| Inside stiffness `E` | 1,600 Pa | Sway, and the dent when pressed |
| Resistance to volume change `K` | 150,000 Pa | Hardly any volume is lost when pressed |
| Weight `rho` | 1,000 kg/m³ | Same as water. Higher is heavier and slower |
| Damping `eta` | about 20 Pa·s | How quickly the sway settles |
| Skin | 1.5 mm, 20 kPa, stiffer beyond 12 % | Wraps the shape so that it does not stretch and sag too far |
| Base | 2×10⁷ Pa/m | Holds it to the rib cage. `slip_limit` gives the base a little play |

### Inside (`Material`)

| Argument | Default | Unit | Meaning |
|---|---|---|---|
| `E` | (required) | Pa | Stiffness. Lower is softer and sways more |
| `nu` | 0.49 | — | Resistance to volume change. Closer to 0.5 keeps the volume. Setting it from `K` with `nu = .5 - E/(6*K)` is recommended |
| `rho` | 1000 | kg/m³ | Weight (density) |
| `eta` | 0 | Pa·s | Damping. Higher stops sooner; too high slows the computation |
| `fiber_k`, `fiber_l0`, `fiber_beta` | 0, 1, 0 | Pa, —, — | Fibres in a given direction. They pull once stretched beyond `fiber_l0` times, and `fiber_beta` makes them stiffer as they stretch. They need directions in the mesh (`fiber_dir`) |
| `c` | 5 | — | Keeps small cells from collapsing. Raise it to 30 to 100 for strong pressing |

**To change the softness, keep `K` fixed and change only `E`.** Changing `E` with a fixed `nu` also changes how the volume is kept.

### Skin (`Skin`)

| Argument | Default | Unit | Meaning |
|---|---|---|---|
| `thickness`, `E` | (required) | m, Pa | Skin thickness and stiffness |
| `pre` | 0 | — | Stretch built in from the start. 0.12 is 12 % |
| `eta` | 0 | Pa·s | Skin damping |
| `lock`, `lock_k` | 0, 0 | —, times | Stretch beyond `lock` gets an extra stiffness of `lock_k` times `E`. It does not stop the stretch; it stiffens sharply. `pre` counts as stretch |
| `nu`, `comp`, `rho` | 0.45, 0.05, 1100 | —, —, kg/m³ | Sideways contraction, stiffness share under compression, weight |

### Holding it to the rib cage (`Anchor`)

| Argument | Default | Unit | Meaning |
|---|---|---|---|
| `k_n`, `k_t` | (required) | Pa/m | Spring stiffness at the base, normal to the surface and along it |
| `slip_limit` | 0 | m | How far it may slide softly along the surface. At 0 it is still held by a stiff spring, not rigidly fixed |
| `slip_k`, `slip_eta` | 0, 0 | Pa/m, Pa·s/m | Spring and damping while sliding (`slip_k` must not exceed `k_t`) |

How easily each attachment point slides can be set with the mesh's `anchor_slip` (a factor on `slip_limit`), for example no sliding at the top of the base and more towards the armpit.

### Colliders (`Collider`)

`Collider(kind, size, k, mu, name, force_limit=None, mass=.25)`

| `kind` | `size` (m) | Use |
|---|---|---|
| `'plane'` | `()` | Floor, wall. Inside is below its own y = 0 |
| `'sphere'` | radius | Ball, fingertip |
| `'box'` | `(x, y, z)` half lengths | Plate, glass |
| `'capsule'` | `(radius, half length of the straight part)`, along its own y | Finger, arm |

- `k` is the pressure per metre of sinking in (Pa/m; 3×10⁷ to 4×10⁷ in the examples), `mu` is friction, `name` is how you read the results
- With a number (N) in `force_limit`, the collider is pulled along its path with at most that force. It does not cut the push-back force itself, so an impact can exceed it. The actual position is read with `sim.collider_poses()`

### Overall (`Sim`)

`Sim(body, materials, skin=None, anchor=None, colliders=(), fps=60, …)`

| Argument | Default | Meaning |
|---|---|---|
| `alpha` | 0 | Damps motion relative to the rib cage (1/s). Add a little when the sway will not stop |
| `gravity` | 9.80665 | Gravity (m/s²), towards −y |
| `self_dist` | 0 | Contact distance between surfaces (m), only between surfaces with different group numbers |
| `dt` | automatic | The inner time step. Halve it when hard impacts break the computation |
| `band`, `cloth` | none | Band and cloth (see "Sag and clothes") |

`NetSim(…, net=0., slack=.045)` is used like `Sim` and adds fibres that stop too much sag.

### To get this, change that

![Balls dropped from the same height, one setting changed at a time](docs/img/params.png)

Balls dropped from the same height, with one setting changed at a time (top: lower value, bottom: higher value; each column is the same moment). With a low K, the volume shrinks instead of bulging sideways.

| To get this | Change | Guide |
|---|---|---|
| Softer / firmer | `E` in `Material` (keep `K`) | 1,000 Pa is very soft, 10,000 Pa is firm |
| Heavier, slower sway | Raise `rho` | Slowing it with weight looks more natural than cutting the sway |
| Longer sway / quicker stop | `eta` | Lower sways longer |
| Keep the volume when pressed | Raise `K` | At 150,000 Pa the example ball loses under 1 % when squashed by 35 % |
| Tauter shape | `E` and `pre` in `Skin` | Pre-stretching makes the bulge look firmer |
| Stop too much stretch or sag | `lock` and `lock_k` in `Skin`, or `net` in `NetSim` | `lock` 0.09 to 0.15 with `lock_k` 30 to 60, `net` 4,000 Pa |
| Give the base some play | `slip_limit` in `Anchor` | Sliding distance (m) |
| Move the base with the arms or shoulders | `sim.move_anchors(offset)` | Offset per attachment point (m, rib cage frame, number of points × 3). It moves during the next frame and stays; 0 returns it |

To change settings while it runs, use `sim.set_material()`, `sim.set_skin()` and `sim.set_band()`. If one returns `False`, call `sim.rebuild()` before the next `frame()`.

```python
E = 1200.                                             # softer; K stays the same
if not sim.set_material(0, E=E, nu=.5 - E/(6*K)):     # 0 is the material number; nu is not recomputed for you
    sim.rebuild()
```

### Sag and clothes

![With and without supporting fibres](docs/img/fibres.png)

- **Fibres against sag** (`NetSim`): they only support when stretched, so the softness to the touch hardly changes. In `examples/fibres.py`, `net` at 4 kPa cuts the sag when hung upside down from 73 mm to 46 mm, and the force when a ball is moved 10 mm to the same place is 0.17 N in both cases
- **Bands** (`Band`): a stretchy ring around the body, for tube tops and straps. Tighten it with `sim.set_band(scale=.76)` and move it up or down with `dz`. It keeps its height in the world frame, so it is not suited to motions that tilt far or turn upside down
- **Cloth** (`Cloth`): a triangle cloth draped over the body, for shirts and tabards. It pushes against the soft parts both ways and only collides with the rigid parts (`rigid_x`). Cloth does not collide with itself

![Dropping cloth](docs/img/cloth.png)

## How accurate is it?

`python tests/run_all.py` compares the engine with problems whose answers are known. All 24 tests with a pass mark pass ([full results](docs/validation.txt)).

| Test | This engine | Theory | Difference |
|---|---|---|---|
| Stiffness in tension | 11,999.7 Pa | 12,000 Pa | −0.003% |
| Sideways contraction (Poisson's ratio) | 0.490025 | 0.49 | +0.005% |
| Vibration frequency | 5.0147 Hz | 5.0168 Hz | −0.040% |
| How the vibration dies out (damping ratio) | 0.046997 | 0.046967 | +0.064% |
| Pressure inside a ball wrapped in skin | 1,982 Pa | 1,977 Pa | +0.26% |
| Band tension | 63.35 N/m | 63.16 N/m | +0.31% |
| Pressure of the band on the body | 0.7875 kPa | 0.7895 kPa | −0.25% |
| Force of a supporting fibre | 9.08375 mN | 9.08375 mN | Same to the digits shown |
| Bending of a beam fixed at one end | 0.3068 mm | 0.3200 mm | −4.1% |
| Force of a plate pressing a sphere | 0.4457 N | 0.4211 N | +5.8% |

### What depends on the mesh resolution

Bending and contact are further off on coarser meshes.

| Cells along one side of the beam section | Bending difference | Cells along the sphere radius | Force difference |
|---|---|---|---|
| 2 | −18.4% | 4 | +28.7% |
| 4 | −7.8% | 8 | +11.4% |
| 8 | −4.1% | 16 | +7.1% |
| | | 32 | +5.8% |

For the sphere, comparing again with the pressing depth minus the slight sinking into the plate (0.05 mm at the finest) gives a difference of about 10 %.

### On a character-like shape

A separately built anime-proportion torso (not published), arms spread, pressed by a glass plate (motion as computed, not exaggerated).

| Pressing | Largest force | Dent | Volume | Min J | Left after letting go |
|---|---|---|---|---|---|
| Glass from the front | 19.9 N | 36 mm | 99.8 to 100.0% | 0.900 | 0.19 mm |
| Glass from the side | 14.6 N | 36 mm | 99.9 to 100.0% | 0.683 | 0.35 mm |

### What has not been compared

- **There is no comparison with measurements of real bodies.** The sway and lag while running have not been checked against real people or a reference FEM
- Body shapes, material values and clothes have not been tried widely
- The effect of the motion's frame rate (30, 60, 120 fps and so on) has not been measured

## Speed

Measured on an RTX 5090 with nothing else using the GPU (`python tests/profile_sim.py`). Above 1 means faster than real time.

| Shape | Cells | Times real time |
|---|---|---|
| `ball()` (a ball touching nothing) | 4,757 | about 7.8 |
| `plate()` (a mound with a ball pressed in) | 5,097 | about 2.1 |
| `dome()` (a bulge on a round base) | 3,885 | about 0.66 |

The speed changes a lot with mesh resolution, material stiffness, colliders and clothes. It is not a promise for a whole character.

## Limits

- Squeezing too hard can turn the inside out (`min_J` shows it)
- Colliders sink in slightly
- Thin, fast objects can pass through each other
- With a coarse time step, mass is added to the cloth to keep the computation stable (`sim.report()['cloth']['mass_added']` shows how much)
- The same settings do not give results identical to the last digits (the GPU adds numbers in a different order each time)

## Troubleshooting

| Problem | Fix |
|---|---|
| A warning or error about the cache folder on the first run | Before starting Python, set the environment variable `WARP_CACHE_PATH` to a folder with ASCII letters and digits only (PowerShell: `$env:WARP_CACHE_PATH = "C:\warp_cache"`). This can happen when the user name has non-ASCII characters |
| `min_J` went to 0 or below | Raise `c` in `Material` to 30 to 100. Press less deep |
| `nan` became `True` after a hard impact | Keep a state with `state = sim.save_state()` beforehand, go back with `sim.load_state(state)` or build it again, halve the step with `sim.rebuild(sim.dt/2)` and compute again |
| The shape jumped on the first frame | Call `settle()` at the first pose before starting `frame()` |
| Too slow | Use bigger cells. Lower `eta` |

## For adult characters

This was made to compute the softness of adult bodies. Please use it for adult characters. This is a request from the author and adds no condition to the license.

## Inspired by

Repositories

- [NVIDIA/warp](https://github.com/NVIDIA/warp)
- [mino-minomushi/NatuPy](https://github.com/mino-minomushi/NatuPy)

X

- [@noburin_0000](https://x.com/noburin_0000) (ノブりん)
- [@1w7g0](https://x.com/1w7g0) (ハライト)
- [@nagi_aiwatch](https://x.com/nagi_aiwatch) (ナギ)
- [@GMstudent016](https://x.com/GMstudent016) (メダマン)
- [@mitten29292](https://x.com/mitten29292) (みとん)
- [@Layla_3D](https://x.com/Layla_3D) (Layla)

## License

[MIT](LICENSE). The engine runs on [NVIDIA Warp](https://github.com/NVIDIA/warp) (Apache 2.0), which is not included here and is installed by `pip`.
