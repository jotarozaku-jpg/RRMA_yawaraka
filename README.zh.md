# RRMA_yawaraka

**Soft-body FEM for anime characters, on the GPU**

让角色的胸部晃起来、按下去、压扁它。

一个用有限元法（FEM）逐帧计算二次元角色胸部和服装柔软度的 Python 库。简单说，就是一个**乳摇模拟器**。「yawaraka」是日语「柔软」的意思。

![落下的球、被拧转的球、被玻璃压住的球](docs/img/banner.png)

每一帧传入胸廓（胸部骨骼）的位置和朝向，就会得到胸部表面各点的位置，以及手或板子带来的力。晃动不是手工 K 出来的：把软硬、重量、皮肤的松紧写成数字，剩下的交给计算。上图是三种情况：落下、拧转、用玻璃按压（橙色是皮肤被拉伸的地方，绿色是接触玻璃的地方，画面用 three.js 绘制）。

[日本語](README.md) · [English](README.en.md) · [原理与调参经验](docs/method.zh.md) · [参考文献](docs/references.md)

- **晃动**：跑、弹、扭的动作里，根部留在胸廓上，前端滞后地晃动，停下后慢慢平息
- **按压、挤拢、托起**：可以用手、手臂（棒）、球、板、地面去碰，带摩擦。按下去的地方凹陷，其他地方相应鼓起
- **用衣服勒住**：有弹性的带子（抹胸、横向系带）和盖在身上的布料（衬衫）
- **用数字决定**：内部的软硬、抗压缩能力、重量、晃动平息的快慢、皮肤的松紧、根部的滑动
- **带测试**：24 项有合格标准的测试（含与理论值的对比）全部通过

> **这是测试版（0.1.0）。需要 NVIDIA 显卡**（不能用 CPU 运行）。
> 不包含角色模型。仓库里只有球、鼓包、圆形底座上的隆起这类简单形状。
> 对比的对象是力学理论值，**不是在真人身上测得的数据**。面向动画和 CG 制作。

## 安装

| 需要 | |
|---|---|
| Python | 3.10 及以上 |
| 显卡 | 支持 CUDA 的 NVIDIA 显卡 |
| Warp | 1.19 及以上、低于 2（`pip` 会一起装好） |
| 其他 | NumPy、SciPy。只有画示例图时需要 Pillow |

目前只在一套环境上测试过：Windows 11、Python 3.10.11、Warp 1.19.0、RTX 5090（驱动 610.88）。

```bash
git clone https://github.com/jotarozaku-jpg/RRMA_yawaraka.git
cd RRMA_yawaraka
pip install -e ".[pictures]"
```

如果只用库本身，也可以 `pip install git+https://github.com/jotarozaku-jpg/RRMA_yawaraka.git`（不含示例和测试）。import 的名字是 `yawaraka` 和 `shapes`。

用下面两条命令确认是否装好：

```bash
python tests/gpu.py        # 显示 cuda:0 OK 就说明显卡可用
python tests/run_all.py    # 24 项测试，RTX 5090 上约 24 秒
```

第一次运行要生成显卡用的代码，会稍微等一会儿。如果出现缓存目录的警告而停下，请看[遇到问题时](#遇到问题时)。

## 先跑一下看看

```bash
python examples/chest.py    # 让胸廓像跑步一样上下动，测量胸部的晃动（见下面的「用在角色的胸部上」）
python examples/press.py    # 把球压进鼓包，测量力和凹陷
```

`press.py` 会把球压进一个柔软的鼓包，然后松开。

```
   time    force    dent   volume  min J
  0.50 s   3.25 N  37.0 mm   99.90 %  0.771      ← 正在按压（力、凹陷、体积）
  1.00 s   3.55 N  40.7 mm   99.89 %  0.770
  1.50 s   0.00 N   0.0 mm  100.00 %  0.958      ← 松开之后
```

图片保存在 `out/press.png`（不需要图片时加 `--no-pictures`）。颜色越深，离刚放好时的形状越远。

![把球压进柔软的鼓包再松开](docs/img/press.png)

| 示例 | 内容 |
|---|---|
| `examples/chest.py` | 让胸廓上的隆起像跑步一样晃动（见下面的「用在角色的胸部上」） |
| `examples/press.py` | 把球压进鼓包再松开 |
| `examples/stiffness.py` | 用不同的软硬夹住同一个球 |
| `examples/fibres.py` | 倒挂起来，对比有没有支撑纤维 |
| `examples/cloth.py` | 把布料落到鼓包上 |

## 用在角色的胸部上

```
角色的胸廓骨骼 ──（每帧的位置和朝向）──▶ Sim ◀── 手、手臂、地面、衣服
                                         │
                  胸部表面各点的位置（世界坐标）、力、体积、单元的压缩程度
                                         │
                          映射到角色的网格上（使用者这边做）
```

`examples/chest.py` 是在没有角色的情况下试这个流程的示例。用 `dome()`（圆形底座上的隆起）代替胸部，让胸廓像跑步一样上下动，并稍微扭转。

```python
import numpy as np
from scipy.spatial.transform import Rotation
from shapes.build import dome
from yawaraka.sim import Sim, Material, Skin, Anchor

E, K = 1600., 150e3                                   # 内部的软硬、抗压缩能力（Pa）
sim = Sim(
    dome().soft(),                                    # 代替胸部的隆起。前方是 +z，上方是 +y
    [Material(E, .5 - E/(6*K), rho=1000., eta=20., c=30.)],
    Skin(.0015, 20e3, eta=60., lock=.12, lock_k=60.), # 1.5 mm 厚的皮肤。拉伸超过 12% 后会急剧变硬
    Anchor(2e7, 2e7),                                 # 把根部固定在胸廓上
    fps=60,
)

def to_rib_cage(points, pose):                        # 世界坐标 → 从胸廓看的坐标
    return Rotation.from_quat(pose[3:]).inv().apply(points - pose[:3])

from examples.chest import rib_cage                   # 示例的胸廓动作。用在角色上时换成胸部骨骼的姿态
poses = [rib_cage(i/60) for i in range(181)]          # [x, y, z, qx, qy, qz, qw]，每帧一个（3 秒）
sim.settle(poses[0])                                  # 放到第一个姿态，让它在重力下稳定
rest = to_rib_cage(sim.surface(), poses[0])           # 稳定后的形状（晃动的基准）

for a, b in zip(poses, poses[1:]):
    sim.frame(a, b)                                   # 从 a 到 b，前进 1/60 秒
    moved = to_rib_cage(sim.surface(), b) - rest      # 从胸廓看的晃动（m）
```

运行 `python examples/chest.py`，胸部前端的运动会像下面这样输出（节选）。

```
  time   rib cage   tip against the rib cage (up, side, front)
 1.20 s   +17.1 mm     +3.6   -0.5   +2.3 mm
 1.25 s   +25.0 mm     +9.9   -0.5   +2.1 mm      ← 胸廓在最高处
 1.30 s   +17.1 mm    +17.4   -1.0   +2.8 mm      ← 前端滞后上升
 1.35 s    -1.6 mm    +16.7   -2.0   +2.8 mm
 1.40 s   -19.3 mm     -0.8   -2.5   +0.0 mm
while running: the tip moves 29.3 mm up and down, 5.7 mm to the side, 7.4 mm back and forth
after stopping: within 0.5 mm of the rest shape 0.20 s later.  lowest min J 0.515 (above 0 = no element turned inside out)
```

胸廓上下 50 mm（每秒 2.6 步）。从胸廓看，胸部前端上下晃动 29 mm，停下 0.20 秒后，各个方向的偏移第一次全部小于 0.5 mm。

### 输入什么

`sim.frame(a, b, [接触物的 a …], [接触物的 b …])` 前进一帧。`frame()` 本身不返回任何东西，算完之后用下面「得到什么」里的方法读取。

| 值 | 含义 |
|---|---|
| `a`, `b` | 这一帧开始和结束时胸廓的姿态，用**世界坐标**的 `[x, y, z, qx, qy, qz, qw]`（米和四元数）。y 朝上，重力朝 −y |
| 接触物的姿态 | 和 `Sim(colliders=…)` 的顺序、数量一致，写法相同 |
| `fps` | 用 `Sim(fps=60)` 设定。一次 `frame()` 前进 `1/fps` 秒，内部会再切成更细的步长计算 |

- 先调用 `sim.settle(第一个姿态)`，把形状放好并让它在重力下稳定。有接触物时写成 `sim.settle(第一个姿态, [接触物的第一个姿态 …])`。第一个姿态不是 `IDENTITY`（原点、无旋转）时，如果直接调用 `frame()`，姿态会在一帧内跳变，可能算崩
- 帧与帧之间，位置会接着上一帧的速度平滑过渡，朝向会在一帧内平滑转动。动作捕捉数据抖动较大时，请先平滑处理
- 计算用的形状，要按胸廓骨骼自己的位置和朝向来做。`dome()` 里 +x 是左、+y 是上、+z 是前。角色胸部骨骼的原点或朝向不同时，先把这个偏差乘到姿态上再传入

### 得到什么

| 写法 | 内容 |
|---|---|
| `sim.surface()` | 表面各点的位置，**世界坐标**（m）。要得到从胸廓看的晃动，用上面的 `to_rib_cage()` 转换 |
| `sim.body.surf_tri` | 绘制表面用的三角形 |
| `sim.report()['contacts'][名字]['force_N']` | 柔软物体推回该接触物的力 `[Fx, Fy, Fz]`（世界坐标，N）。大小用 `np.linalg.norm(…)` 求。不含来自布料的力 |
| `sim.report()['contacts'][名字]['max_indent_mm']` | 接触中的点，从未变形的形状（跟着胸廓移动后的形状）沿按压方向移动的最大距离（mm）。离开后为 0 |
| `sim.report()['contacts'][名字]['max_depth_mm']` | 表面陷入接触物内部有多深（mm） |
| `sim.report()['volume_m3']` | 由表面求出的体积（m³），用于封闭的形状 |
| `sim.report()['min_J']` | 单元体积比的最小值。1 表示体积不变。**0 及以下表示压扁或翻转**，这时的结果不能用 |
| `sim.report()['nan']` | 为 `True` 时说明计算已经崩了 |

### 映射到角色的网格上

这个仓库只包含计算部分。**不包含读取 VRM、FBX，提取骨骼动画，以及和 Blender、Unity 的连接。**

- 胸廓的姿态，从角色的胸部骨骼逐帧取出，改写成上面的格式
- 要驱动一个和计算网格不同的、更细的显示用网格时，可以用 `shapes.build.disp(grid, 顶点, 面)` 把显示用的顶点对应到网格的单元上。用返回的 `cell`（单元编号）和 `w`（单元 8 个角的权重），每帧从 `sim.nodes()`（网格点的世界坐标）算出位置。`cell` 为 −1 的顶点在网格之外，让它们跟着胸廓动
- 如果角色的站姿本身已经是受重力下垂的形状，就以 `settle()` 之后的形状为基准，只加上相对它的偏移（避免重复施加重力）

## 制作胸部的形状

形状用一个「内部为负、外部为正」的函数（有符号距离函数）来写。附着在胸廓上的形状，范本是 `shapes/build.py` 里的 `dome()`，下面是改了尺寸的版本。

| 要决定的 | 含义 |
|---|---|
| 外表面（`skin`） | 胸部外侧的形状 |
| 计算范围（`keep`） | 当作柔软物体计算的部分。不包括胸廓内部 |
| 底座面（`wall`） | 胸廓的表面。根部的固定点会建在这里 |
| 范围（`lo`, `hi`）和单元大小（`h`） | 形状四周至少留一个单元的余量。`h` 可以从 6〜10 mm 左右开始 |

```python
import numpy as np
from shapes.build import Hexes, join, nets, ellipsoid

h = .006                                                                  # 单元大小（m）
R = .165                                                                  # 用半径 165 mm 的竖直圆柱表示胸廓
rib = lambda p: np.sqrt(p[:, 0]**2 + (p[:, 2] + R)**2 + 1e-12) - R       # 胸廓的表面（前方是 +z）
chest = lambda p: ellipsoid(p, [0, -.005, .024], [.068, .062, .064])     # 胸部外形：中心和 x、y、z 半径（m）
grid = Hexes(chest, lambda p: -rib(p) - .7*h, [-.09, -.09, -.05], [.09, .09, .11], h)
body = join(grid, chest, rib,                                             # 在胸廓表面上建立根部的固定点
            nets(lambda p: np.maximum(rib(p), np.abs(p[:, 1]) - .085), [-.1, -.1, -.06], [.1, .1, .02], h, 4)).soft()
# 用 body 代替上例中的 dome().soft() 传给 Sim(…)（4,984 个单元、375 个固定点）
```

- 不传底座面（`wall`）和底座网格，就不会生成固定点，形状不附着在胸廓上，会在重力下掉下去
- 左右两侧写成一个函数时，不相连的一侧可能会消失。可以让它们在乳沟处相连，或者左右各用一个 `Sim`
- 要让左右胸部互相接触，就把两侧放进同一个 `Sim`，设定 `Sim(self_dist=…)`，并给 `join(…, part=…)` 传一个「为每个表面点返回左或右编号」的函数
- 用其他工具做的六面体网格也能用：把数组放进 `yawaraka/body.py` 的 `SoftBody`（节点顺序见[原理与调参经验](docs/method.zh.md)第 4 章）

## 参数

### 先试这些值（角色的胸部）

这是在另外制作的二次元体型躯干模型（不包含在本仓库中）上，胸部所用的值。请以此为起点，按自己的形状调整。

```python
from yawaraka.sim import Sim, Material, Skin, Anchor

E, K = 1600., 150e3
inside = Material(E, nu=.5 - E/(6*K), rho=1000., eta=20.,
                  fiber_k=3e3, fiber_l0=1.10, fiber_beta=10.)          # 纤维只在网格带有方向时才起作用
skin   = Skin(.0015, 20e3, eta=60., lock=.12, lock_k=60.)
held   = Anchor(2e7, 2e7)                                              # 固定根部
slides = Anchor(2e7, 2e7, slip_limit=.025, slip_k=2.5e4, slip_eta=600.)   # 让根部滑动 25 mm 左右

sim = Sim(body, [inside], skin, held, fps=60)                          # body 是上面做好的形状
```

这里的 `c` 是默认的 5。需要用力按压时，像上面的示例一样提高到 30。

| 部位 | 值 | 目的 |
|---|---|---|
| 内部软硬 `E` | 1,600 Pa | 晃动，以及按压时的凹陷 |
| 抗压缩能力 `K` | 150,000 Pa | 按压时体积几乎不减少 |
| 重量 `rho` | 1,000 kg/m³ | 和水一样。调高会更重、晃得更慢 |
| 阻尼 `eta` | 约 20 Pa·s | 晃动平息的快慢 |
| 皮肤 | 厚 1.5 mm、20 kPa、超过 12% 后变硬 | 包住形状，不让它拉伸、下垂得太厉害 |
| 根部 | 2×10⁷ Pa/m | 固定在胸廓上。用 `slip_limit` 给根部一点余量 |

### 内部（`Material`）

| 参数 | 默认值 | 单位 | 含义 |
|---|---|---|---|
| `E` | （必填） | Pa | 软硬。越小越软，晃得越大 |
| `nu` | 0.49 | — | 抗压缩能力。越接近 0.5 越能保持体积。推荐由 `K` 用 `nu = .5 - E/(6*K)` 求出 |
| `rho` | 1000 | kg/m³ | 重量（密度） |
| `eta` | 0 | Pa·s | 阻尼。越大停得越快，太大会让计算变慢 |
| `fiber_k`, `fiber_l0`, `fiber_beta` | 0, 1, 0 | Pa, —, — | 指定方向的纤维。拉伸超过 `fiber_l0` 倍后开始受力，`fiber_beta` 让它越拉越硬。网格里要有方向（`fiber_dir`）才起作用 |
| `c` | 5 | — | 防止小单元被压塌的强度。用力按压时提高到 30〜100 |

**改变软硬时，保持 `K` 不变，只改 `E`。** 如果固定 `nu` 去改 `E`，保持体积的方式也会跟着变。

### 皮肤（`Skin`）

| 参数 | 默认值 | 单位 | 含义 |
|---|---|---|---|
| `thickness`, `E` | （必填） | m, Pa | 皮肤的厚度和硬度 |
| `pre` | 0 | — | 一开始就带有的拉伸。0.12 就是 12% |
| `eta` | 0 | Pa·s | 皮肤的阻尼 |
| `lock`, `lock_k` | 0, 0 | —, 倍 | 拉伸超过 `lock` 的部分，再加上 `E` 的 `lock_k` 倍的硬度。不是拦住拉伸，而是急剧变硬。`pre` 也算在拉伸里 |
| `nu`, `comp`, `rho` | 0.45, 0.05, 1100 | —, —, kg/m³ | 横向收缩、受压时硬度的比例、重量 |

### 固定在胸廓上的方式（`Anchor`）

| 参数 | 默认值 | 单位 | 含义 |
|---|---|---|---|
| `k_n`, `k_t` | （必填） | Pa/m | 根部弹簧的硬度，分别对应垂直于表面和沿着表面的方向 |
| `slip_limit` | 0 | m | 沿表面可以柔和滑动的距离。设为 0 也只是用很硬的弹簧固定，并不是完全锁死 |
| `slip_k`, `slip_eta` | 0, 0 | Pa/m, Pa·s/m | 滑动范围内的弹簧和阻尼（`slip_k` 不能大于 `k_t`） |

每个固定点的滑动难易，可以用网格的 `anchor_slip`（乘在 `slip_limit` 上的倍率）来调。比如根部上方不滑、越靠近腋下越能滑。

### 接触物（`Collider`）

`Collider(kind, size, k, mu, name, force_limit=None, mass=.25)`

| `kind` | `size`（m） | 用途 |
|---|---|---|
| `'plane'` | `()` | 地面、墙。自身 y = 0 以下是内部 |
| `'sphere'` | 半径 | 球、指尖 |
| `'box'` | `(x, y, z)` 各自的一半长度 | 板、玻璃 |
| `'capsule'` | `(半径, 直线部分的一半长度)`，沿自身 y 方向 | 手指、手臂 |

- `k` 是每陷入 1 m 产生的压力（Pa/m，示例中为 3×10⁷〜4×10⁷），`mu` 是摩擦，`name` 是读取结果时用的名字
- 给 `force_limit` 填一个数（N）时，接触物会被最多这么大的力拉着沿设定的路径移动。它不是直接截断反推力的机制，所以撞击的势头可能会超过这个值。实际位置用 `sim.collider_poses()` 读取

### 整体（`Sim`）

`Sim(body, materials, skin=None, anchor=None, colliders=(), fps=60, …)`

| 参数 | 默认值 | 含义 |
|---|---|---|
| `alpha` | 0 | 减弱相对胸廓的运动（1/s）。晃动停不下来时稍微加一点 |
| `gravity` | 9.80665 | 重力（m/s²），朝向 −y |
| `self_dist` | 0 | 表面之间的接触距离（m），只在组编号不同的表面之间起作用 |
| `dt` | 自动 | 内部时间步长。用力撞击导致算崩时减半 |
| `band`, `cloth` | 无 | 带子和布料（见下面的「下垂与衣服」） |

`NetSim(…, net=0., slack=.045)` 的用法和 `Sim` 相同，额外加入防止过度下垂的纤维。

### 想要某种效果，该改哪里

![每次只改一个参数，从同一高度落下的球](docs/img/params.png)

从同一高度落下的球，每次只改一个参数（上面是小的值，下面是大的值，每一列是同一时刻）。K 小的时候，体积会减少，而不是向两侧鼓起。

| 想要的效果 | 改哪里 | 参考 |
|---|---|---|
| 更软／更硬 | `Material` 的 `E`（`K` 不变） | 1,000 Pa 非常软，10,000 Pa 比较结实 |
| 更重、晃得更慢 | 调高 `rho` | 用重量让它变慢，比削减晃动幅度更自然 |
| 晃得更久／更快停下 | `eta` | 越小晃得越久 |
| 按压时体积不减少 | 调高 `K` | 150,000 Pa 时，示例的球压扁 35% 体积减少不到 1% |
| 让形状更紧绷 | `Skin` 的 `E`、`pre` | 预先拉伸，隆起看起来更挺 |
| 防止过度拉伸、下垂 | `Skin` 的 `lock`、`lock_k`，或 `NetSim` 的 `net` | `lock` 0.09〜0.15、`lock_k` 30〜60，`net` 4,000 Pa |
| 给根部留点余量 | `Anchor` 的 `slip_limit` | 可滑动的距离（m） |
| 让根部跟着手臂、肩膀移动 | `sim.move_anchors(offset)` | 每个固定点的移动量（从胸廓看的 m，固定点数 × 3）。在下一帧移动并停在那里，给 0 就复位 |

在运行途中修改时，用 `sim.set_material()`、`sim.set_skin()`、`sim.set_band()`。如果返回 `False`，请在下一次 `frame()` 之前调用 `sim.rebuild()`。

```python
E = 1200.                                             # 变软一些，K 保持不变
if not sim.set_material(0, E=E, nu=.5 - E/(6*K)):     # 0 是材料编号。nu 不会自动重算
    sim.rebuild()
```

### 下垂与衣服

![有无支撑纤维的对比](docs/img/fibres.png)

- **防止过度下垂的纤维**（`NetSim`）：只在被拉伸时起支撑作用，所以摸上去的柔软度几乎不变。在 `examples/fibres.py` 中，把 `net` 设为 4 kPa，倒挂时的下垂从 73 mm 减少到 46 mm，把球推进到同一位置（10 mm）时的力两者都是 0.17 N
- **带子**（`Band`）：缠在身体上的弹性圈，用于抹胸、横向系带。用 `sim.set_band(scale=.76)` 勒紧，用 `dz` 上下移动。它按世界坐标保持高度，所以不适合大幅倾斜或倒立的动作
- **布料**（`Cloth`）：盖在身体上的三角形布料，用于衬衫、前挂布。和柔软的部分互相推挤，和坚硬的部分（`rigid_x`）只是碰撞。布料自身之间没有碰撞

![让布料落下](docs/img/cloth.png)

## 算得准不准？

`python tests/run_all.py` 会和答案已知的问题做对比。24 项有合格标准的测试全部通过（[完整结果](docs/validation.txt)）。

| 测试 | 本引擎 | 理论值 | 偏差 |
|---|---|---|---|
| 拉伸刚度 | 11,999.7 Pa | 12,000 Pa | −0.003% |
| 横向收缩（泊松比） | 0.490025 | 0.49 | +0.005% |
| 振动频率 | 5.0147 Hz | 5.0168 Hz | −0.040% |
| 振动衰减（阻尼比） | 0.046997 | 0.046967 | +0.064% |
| 包着皮肤的球的内压 | 1,982 Pa | 1,977 Pa | +0.26% |
| 带子的张力 | 63.35 N/m | 63.16 N/m | +0.31% |
| 带子压在身体上的压力 | 0.7875 kPa | 0.7895 kPa | −0.25% |
| 支撑纤维的力 | 9.08375 mN | 9.08375 mN | 显示的位数内一致 |
| 一端固定的梁的挠度 | 0.3068 mm | 0.3200 mm | −4.1% |
| 用平板压球的力 | 0.4457 N | 0.4211 N | +5.8% |

### 随网格粗细变化的部分

弯曲和接触在网格越粗时偏差越大。

| 梁截面一边的划分数 | 挠度偏差 | 球半径的划分数 | 压力偏差 |
|---|---|---|---|
| 2 | −18.4% | 4 | +28.7% |
| 4 | −7.8% | 8 | +11.4% |
| 8 | −4.1% | 16 | +7.1% |
| | | 32 | +5.8% |

压球的测试中，如果用扣除平板上轻微陷入量（最细时 0.05 mm）之后的压入深度重新对比，偏差约为 10%。

### 在面向角色的形状上的表现

在另外制作的二次元体型躯干模型（未公开）上，双臂张开，用玻璃板按压的结果（动作按计算原样呈现，没有夸张）。

| 按压方式 | 最大的力 | 凹陷 | 体积 | 最小 J | 松开后的残留 |
|---|---|---|---|---|---|
| 玻璃从正面压 | 19.9 N | 36 mm | 99.8〜100.0% | 0.900 | 0.19 mm |
| 玻璃从侧面压 | 14.6 N | 36 mm | 99.9〜100.0% | 0.683 | 0.35 mm |

### 没有对比过的

- **没有和在真人身上测得的数据对比过。** 跑步时的晃动幅度和滞后，没有和真人或参考的 FEM 对照过
- 身体形状、材料值、衣服的组合，还没有大范围地试过
- 动作数据帧率（30、60、120 fps 等）带来的差别没有测过

## 速度

在 RTX 5090 上、显卡没有被其他程序占用时的实测（`python tests/profile_sim.py`）。大于 1 表示比实际时间算得快。

| 形状 | 单元数 | 是实时的几倍 |
|---|---|---|
| `ball()`（不接触任何东西的球） | 4,757 | 约 7.8 |
| `plate()`（压着球的鼓包） | 5,097 | 约 2.1 |
| `dome()`（圆形底座上的隆起） | 3,885 | 约 0.66 |

速度会随网格粗细、材料软硬、接触物和衣服大幅变化，不代表一整个角色的速度。

## 局限

- 夹得太紧时，内部可能会翻转（可以从 `min_J` 看出来）
- 接触物会有轻微的陷入
- 快速移动的薄物体之间可能会穿透
- 布料的步长太粗时，为了保持计算稳定会给布料加上质量（可以用 `sim.report()['cloth']['mass_added']` 查看）
- 相同设置下，结果的最后几位数也不会完全一致（因为显卡每次做加法的顺序都不同）

## 遇到问题时

| 现象 | 处理 |
|---|---|
| 第一次准备时出现缓存目录的警告或错误 | 启动 Python 之前，把环境变量 `WARP_CACHE_PATH` 设为只含半角英文字母和数字的文件夹（PowerShell：`$env:WARP_CACHE_PATH = "C:\warp_cache"`）。用户名里有非 ASCII 字符时可能会出现 |
| `min_J` 变成 0 或以下 | 把 `Material` 的 `c` 提高到 30〜100。压得浅一些 |
| 用力撞击后 `nan` 变成 `True` | 事先用 `state = sim.save_state()` 保存，用 `sim.load_state(state)` 恢复或重新创建，再用 `sim.rebuild(sim.dt/2)` 把步长减半重新计算 |
| 第一帧形状就跳了 | 先用第一个姿态调用 `settle()`，再开始 `frame()` |
| 太慢 | 把单元调大，把 `eta` 调低 |

## 只用于成年角色

这是为了计算成年人身体的柔软度而做的。请只用于成年角色。这是作者的请求，并不给许可证增加条件。

## 参考

仓库

- [NVIDIA/warp](https://github.com/NVIDIA/warp)
- [mino-minomushi/NatuPy](https://github.com/mino-minomushi/NatuPy)

X

- [@noburin_0000](https://x.com/noburin_0000)（ノブりん）
- [@1w7g0](https://x.com/1w7g0)（ハライト）
- [@nagi_aiwatch](https://x.com/nagi_aiwatch)（ナギ）
- [@GMstudent016](https://x.com/GMstudent016)（メダマン）
- [@mitten29292](https://x.com/mitten29292)（みとん）
- [@Layla_3D](https://x.com/Layla_3D)（Layla）

## 许可证

[MIT](LICENSE)。底层使用 [NVIDIA Warp](https://github.com/NVIDIA/warp)（Apache 2.0）。Warp 不包含在本仓库中，会通过 `pip` 安装。
