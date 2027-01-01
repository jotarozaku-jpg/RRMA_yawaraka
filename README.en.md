# RRMA_yawaraka

**Press, squeeze, twist and shake soft things: a small physics engine that runs on the GPU**

![Balls dropped, twisted, and pressed with glass](docs/img/banner.png)

From the left: dropped, twisted, pressed with glass. Orange is where the skin has stretched, green is where it touches the glass. Computed with this engine, drawn with three.js.

Choose how soft an object is and say how other things move against it. For every frame you get back its **shape** and the **forces** on it. Nothing is animated by hand: each frame is computed with the finite element method (FEM). *Yawaraka* is Japanese for "soft".

[日本語](README.md) · [简体中文](README.zh.md) · [How it works and tuning tips](docs/method.en.md)

- Press one place and it dents, while the rest bulges out. Let go and the shape comes back
- Stiffness, resistance to compression, how fast the wobble dies down and how tight the skin is are all plain numbers
- Cloth on top, a tightening band, or hanging the object upside down also work
- A 20 cm ball runs at about 7.8 times real time (RTX 5090)

> **An NVIDIA GPU is required.** It does not run on a CPU.
> Tested on one setup only: Windows 11, Python 3.10, Warp 1.19.0, RTX 5090.

## What is it for?

It was written to compute the softness of anime-style characters, such as chest and clothing motion. It is meant for animation and computer graphics.

In short, it works as a **breast jiggle simulator**. Beyond the bounce itself, it computes the shape and force when the chest is pressed, pushed together, lifted or held in by clothing.

Only simple shapes are included: balls, mounds and plates. There are no character models. It is a building block for Python, not an add-on for Blender or Unity.

If you only need light breast sway, [NatuPy](https://github.com/mino-minomushi/NatuPy) is a better fit and needs no GPU. This engine is for when you also want to touch, press and squash things.

## Install

With Python 3.10 or later:

```bash
git clone https://github.com/jotarozaku-jpg/RRMA_yawaraka.git
cd RRMA_yawaraka
pip install -r requirements.txt
```

## Try it

```bash
python examples/press.py
```

This presses a ball into a soft mound and lets go. The first run takes a little longer while the GPU code is prepared.

```
   time    force    dent   volume  min J
  0.50 s   3.25 N  37.0 mm   99.90 %  0.771      <- pressing: force, dent, volume
  1.00 s   3.55 N  40.7 mm   99.89 %  0.770
  1.50 s   0.00 N   0.0 mm  100.00 %  0.958      <- after letting go
```

The picture is saved to `out/press.png`. Darker means further from the original shape.

![A ball pressed into a soft mound and released](docs/img/press.png)

There are three more examples.

| Example | What it does |
|---|---|
| `examples/stiffness.py` | Squeezes the same ball with different settings |
| `examples/fibres.py` | Hangs the mound upside down, with and without supporting fibres |
| `examples/cloth.py` | Drops a cloth on the soft mound |

![Cloth dropped on a soft mound](docs/img/cloth.png)

## How to use it

This drops a ball on the floor and prints its height and the force. Save it inside this folder and run it.

```python
from shapes.build import ball
from yawaraka.sim import Sim, Material, Skin, Collider, IDENTITY

# 1. Make a soft ball
E, K = 5000., 150e3                         # stiffness of the inside, resistance to compression (Pa)
sim = Sim(
    ball(.2).soft(),                        # a ball 20 cm across
    [Material(E, .5 - E/(6*K), eta=25.)],   # eta: how fast the wobble dies down
    Skin(.0015, 40e3, eta=60.),             # skin thickness (m) and stiffness (Pa)
    colliders=[Collider('plane', (), 4e7, .3, 'floor')],   # the floor: contact stiffness 4e7, friction .3
)

# 2. Put the floor 10 cm below the ball
base, floor = IDENTITY, IDENTITY.copy()
floor[1] = -.2                              # height (m)

# 3. Step one frame (1/60 s) at a time and look at the shape and the force
for i in range(1, 61):
    sim.frame(base, base, [floor], [floor])
    if i % 10 == 0:
        y = sim.surface()[:, 1]
        force = sim.report()['contacts']['floor']['force_N'][1]
        print(f'{i/60:.2f} s   height {1000*(y.max() - y.min()):3.0f} mm   force {abs(force):3.0f} N')
```

```
0.17 s   height 165 mm   force 130 N      <- lands and flattens
0.33 s   height 183 mm   force  15 N      <- bounces back
   …
1.00 s   height 156 mm   force  42 N      <- settling to the weight of the ball (about 41 N)
```

To use it from a program in another folder, install it with `pip install -e .`.

### What you give it

`sim.frame(base_start, base_end, [object_start, …], [object_end, …])` moves everything forward by one frame. The base is what the soft part is attached to, such as a bone or the rib cage. For a loose ball, just pass `IDENTITY`.

A position and rotation is seven numbers, `[x, y, z, qx, qy, qz, qw]`: first the position (metres, y up), then the rotation (quaternion).

| Object | `kind` | `size` (m) |
|---|---|---|
| Flat surface (floor, wall) | `'plane'` | `()` |
| Ball | `'sphere'` | radius |
| Box or thin plate | `'box'` | half lengths `(x, y, z)` |
| Rod, finger, arm | `'capsule'` | `(radius, half length of the straight part)` |

Add `force_limit=12.` and the object pushes with no more than that force (N).

### What you get back

| Code | Meaning |
|---|---|
| `sim.surface()` | Positions of the surface points (m). The triangles for drawing are in `sim.body.surf_tri` |
| `sim.report()['contacts'][name]['force_N']` | Force on that object (N) |
| `sim.report()['contacts'][name]['max_indent_mm']` | Deepest dent (mm) |
| `sim.report()['volume_m3']` | Volume (m³) |
| `sim.report()['min_J']` | How crushed the inside is. 1 is undisturbed; **0 or less means it turned inside out** and the result cannot be used |
| `sim.report()['nan']` | `True` if the calculation has broken down |

## What to change for the look you want

![Balls dropped from the same height, with one setting changed at a time](docs/img/params.png)

Balls dropped from the same height, with one setting changed at a time (small value on top, large value below; each column shows the same moment). With a small K the ball loses volume instead of bulging sideways.

| I want it to… | Change | Typical values |
|---|---|---|
| be softer / firmer | `E` in `Material` | 1,000 is very soft, 10,000 is firm |
| keep its volume when squashed | raise `K` (`nu = .5 - E/(6*K)`) | with 150,000, squeezing by 35% loses less than 1% |
| wobble longer / stop sooner | `eta` in `Material` | smaller wobbles longer; large values run slower |
| sway heavily and slowly | raise `rho` in `Material` | 1,000 is the density of water |
| have a tighter surface | `E` in `Skin` | 40,000 in the code above |
| start out stretched | `pre` in `Skin` | 0.12 means stretched by 12% |
| stop stretching too far | `lock` and `lock_k` in `Skin` | 0.09 to 0.15, and 30 |
| slide a little over its base | `slip_limit` in `Anchor` | distance in metres; 0 is fixed |
| sag less | `NetSim(net=…)` instead of `Sim` | see below |

![With and without supporting fibres](docs/img/fibres.png)

To change a setting while it runs, use `set_material()`, `set_skin()` and so on. If one returns `False`, call `rebuild()` before the next `frame()`.

## Use your own shape

A shape is a formula that is negative inside and positive outside. This makes a wide ellipsoid:

```python
from shapes.build import Hexes, join, ellipsoid

shape = lambda p: ellipsoid(p, [0, 0, 0], [.12, .07, .08])   # centre, and the radii along x, y and z (m)
grid = Hexes(shape, lambda p: 0*p[:, 0] - 1, [-.14]*3, [.14]*3, .010)   # the region and the size of one cell
body = join(grid, shape, None, None).soft()                  # pass this to Sim(…) as the first argument
```

Model files such as OBJ or VRM cannot be loaded directly. Section 4 of [How it works and tuning tips](docs/method.en.md) explains shapes attached to a base and meshes made with other tools.

## When something goes wrong

| What happened | What to do |
|---|---|
| `min_J` fell to 0 or below | Raise `c` in `Material` to 30–160, or press less deeply |
| A hard impact made `nan` turn `True` | Call `sim.rebuild(sim.dt/2)` before you start, to halve the time step |
| A warning or error about the cache folder on the first run | Set the environment variable `WARP_CACHE_PATH` to a folder whose path uses only ASCII characters, such as `C:/warp_cache`. This can happen when the user name contains other characters |
| It is slow | Use larger cells, or lower `eta` |

## How accurate is it?

`python tests/run_all.py` compares the engine with problems whose answers are known. All 24 pass/fail tests pass ([full output](docs/validation.txt)).

| Test | This engine | Theory |
|---|---|---|
| Stiffness in tension | 11,999.7 Pa | 12,000 Pa |
| Speed of a shear wobble | 5.0147 Hz | 5.0168 Hz |
| Pressure inside a ball wrapped in skin | 1,982 Pa | 1,977 Pa |
| Tension of a band | 63.4 N/m | 63.2 N/m |
| Bending of a beam held at one end | 0.307 mm | 0.320 mm |
| Force of a flat plate on a ball | 0.446 N | 0.421 N |

The last two are off by 4 to 6%. They get closer to theory as the cells get smaller, but for the ball the difference is about 10% once the slight overlap with the plate is taken into account. **Nothing has been compared with measurements on people.**

## Speed

Measured on an RTX 5090 with `python tests/profile_sim.py`. Above 1 is faster than real time.

| Shape | Cells | Times real time |
|---|---|---|
| `ball()`, touching nothing | 4,757 | about 7.8 |
| `plate()`, a mound with a ball pressed into it | 5,097 | about 2.1 |
| `dome()`, a bulge on a round base | 3,885 | about 0.66 |

## Limits

- Squeeze too hard and the inside can turn inside out (`min_J` tells you)
- Objects overlap very slightly where they touch
- Fast, thin objects can pass through each other
- Two runs with the same settings do not match to the last digits, because the GPU adds numbers in a different order each time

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

[MIT](LICENSE). The engine runs on [NVIDIA Warp](https://github.com/NVIDIA/warp) (Apache 2.0), which is not included here and is installed with `pip`.
