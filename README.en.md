# RRMA_yawaraka

[日本語](README.md) ｜ **English** ｜ [简体中文](README.zh.md)

A small GPU physics engine for soft things. Press, squeeze, shake or hang an object, and get its shape and the forces from a finite element simulation instead of hand-tuned motion. *Yawaraka* is Japanese for "soft".

![A ball pressed into a soft mound and released](docs/img/press.png)

The darker the colour, the further the surface has moved from its original shape.

It was first written to compute the softness of stylised 2D-look characters, such as chest and clothing motion. The samples in this repository are simple shapes only: balls, mounds and plates. No character models are included.

## Features

- **Inside**: hexahedral finite elements that keep their volume through large deformation
- **Skin**: a thin membrane under tension, which can stiffen sharply beyond a chosen stretch
- **Attachment**: fixed to a base, or free to slide over it by a set distance
- **Contact**: sphere, box, capsule and plane, with friction and an optional limit on the pushing force; self-contact
- **Worn items**: a tightening band, and cloth over the body
- **Crossed fibres** (`NetSim`): support in tension only, so that very soft objects do not sag too far
- **Numbers**: force, dent depth, volume, energy and element distortion at any time

## Run it

An NVIDIA GPU is required; it does not run on the CPU. Python 3.10 or newer is needed. It has been tested on one setup only: Windows 11, Python 3.10, Warp 1.19.0 and an RTX 5090.

```
git clone https://github.com/jotarozaku-jpg/RRMA_yawaraka.git
cd RRMA_yawaraka
pip install -r requirements.txt
python examples/press.py
```

The first run takes longer because the GPU code is compiled. Pictures are saved in `out/`. To use the engine from another folder, install it with `pip install -e .`.

If a warning says that GPU code cannot be compiled in the cache folder, set the environment variable `WARP_CACHE_PATH` to a folder with only ASCII characters in its path, such as `C:/warp_cache`. This can happen when your user name contains non-ASCII characters.

| Example | What it shows |
|---|---|
| `examples/press.py` | A ball pressed into a soft mound and released (picture above) |
| `examples/stiffness.py` | The same ball squeezed with different materials |
| `examples/fibres.py` | A mound hung upside down, with and without fibres |
| `examples/cloth.py` | Cloth dropped over a soft mound |

![Cloth dropped over a soft mound](docs/img/cloth.png)

## Shortest example

```python
from shapes.build import ball
from yawaraka.sim import Sim, Material, Skin, Collider, IDENTITY

E, K = 3000., 150e3                                  # stiffness and resistance to volume change, Pa
sim = Sim(ball(.2).soft(),                           # a ball 20 cm across
          [Material(E, .5 - E/(6*K), eta=25.)],
          Skin(.0015, 40e3, eta=60.),
          colliders=[Collider('plane', (), 4e7, .3, 'floor')])   # contact stiffness (Pa/m), friction

floor = IDENTITY.copy()
floor[1] = -.101                                     # height in m, y is up; a pose is x, y, z + quaternion x, y, z, w
for _ in range(120):                                 # 120 frames of 1/60 s
    sim.frame(IDENTITY, IDENTITY, [floor], [floor])  # start and end of the base, then of the colliders

print(sim.surface().shape, sim.report())
```

## Main settings

![Different stiffness and volume control](docs/img/stiffness.png)

A 20 cm ball squeezed by 35%. The ball on the far right is the second one with a lower K (resistance to volume change): its volume drops to 91.5%.

| Setting | Meaning | Guide |
|---|---|---|
| `Material.E` | Stiffness of the inside (Pa) | 1,000 is very soft, 10,000 is firm |
| `Material.nu` | Volume control; use `.5 - E/(6*K)` | K = 150,000 loses less than 1% in the picture above |
| `Material.eta` | How quickly motion settles (Pa·s) | Higher settles sooner but needs smaller steps |
| `Material.c` | Resistance to corners of an element collapsing | Default 5; try 30–160 if hard pushes invert elements |
| `Skin.E` | Skin stiffness (Pa) | 40,000 in the example above |
| `Skin.pre` | How far the skin is stretched from the start, which puts it under tension | 0.12 means 12% |
| `Skin.lock` | Strain at which the skin begins to stiffen sharply (`pre` included) | 0.09–0.15 |
| `Skin.lock_k` | Stiffness added beyond that point, as a multiple of `E` | 0, the default, turns it off; for example 30 |
| `Anchor.slip_limit` | Distance an anchor may slide over the base (m) | 0 means fixed |
| `NetSim(net=…)` | Stiffness of the crossed fibres (Pa) | See below |

![With and without fibres](docs/img/fibres.png)

If a function that changes a setting, such as `set_material()` or `set_skin()`, returns `False`, call `rebuild()` before the next `frame()`. It means that a smaller time step is needed.

## Is it right?

`python tests/run_all.py` compares the engine with theory and with a simpler version of the same formulas. It also checks what happens when settings and poses change along the way. At release, all 24 pass/fail checks pass; one more entry only measures speed. The full output is in [docs/validation.txt](docs/validation.txt).

| Test | Computed | Theory |
|---|---|---|
| Stiffness in tension | 11,999.7 Pa | 12,000 Pa |
| Shear vibration | 5.0147 Hz | 5.0168 Hz |
| Cantilever deflection (finest mesh) | 0.307 mm | 0.320 mm |
| Force on a sphere pressed by a plane (finest mesh) | 0.446 N | 0.421 N |
| Pressure inside a ball wrapped in skin | 1,982 Pa | 1,977 Pa |
| Tension of a band | 63.4 N/m | 63.2 N/m |

The beam and the sphere approach theory as the mesh is refined, but are still 4–6% off on the finest mesh. For the sphere, the difference is about 10% once the overlap with the plane is subtracted.

## Speed

Measured on an RTX 5090 with `python tests/profile_sim.py`. Above 1 is faster than real time.

| Shape | Elements | Steps per 1/60 s | Times real time |
|---|---|---|---|
| `ball()` (inside and skin; no anchors, no contact) | 4,757 | 123 | about 7.8 |
| `plate()` (with a ball pressed into it) | 5,097 | 309 | about 2.1 |
| `dome()` | 3,885 | 1,272 | about 0.66 |

The number of steps is mostly set by the smallest, most distorted element.

## Limits

- Elements can turn inside out when squeezed too hard. Do not trust a result whose `report()["min_J"]` is 0 or less
- Contact pushes back like a spring, so objects overlap very slightly
- Fast, thin objects can pass through each other
- The GPU adds numbers in a different order each time, so results do not match to the last digits
- It is made for animation and computer graphics; other uses were not considered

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
