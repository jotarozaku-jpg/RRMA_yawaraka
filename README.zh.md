# RRMA_yawaraka

**按压、夹紧、拧转、晃动柔软的物体：在 GPU 上运行的小型物理引擎**

![落下的球、被拧转的球、被玻璃压住的球](docs/img/banner.png)

从左到右：落下、拧转、用玻璃按压。橙色是皮肤被拉伸的地方，绿色是接触玻璃的地方。计算用的是本引擎，画面用 three.js 绘制。

设定好物体有多软，再告诉它别的东西怎么碰过来，每一帧都会得到它的**形状**和受到的**力**。晃动不是手工调出来的，而是每一帧都用有限元法（FEM）计算。「yawaraka」是日语「柔软」的意思。

[日本語](README.md) · [English](README.en.md) · [原理和调参技巧](docs/method.zh.md)

- 按下去的地方会凹陷，别的地方相应鼓起；松开后恢复原状
- 软硬、抗压缩能力、晃动停下来的快慢、皮肤的松紧，都用数字调整
- 也可以盖上布料、用带子勒紧，或者倒挂起来
- 直径 20 cm 的球，计算速度约为实时的 7.8 倍（RTX 5090）

> **需要 NVIDIA 显卡。** 不能用 CPU 运行。
> 目前只在一套环境上测试过：Windows 11、Python 3.10、Warp 1.19.0、RTX 5090。

## 用来做什么？

最初是为了计算二次元角色身体的柔软感（胸部和服装的运动）而写的，面向动画和 CG 制作。

简单说，就是一个**乳摇模拟器**。除了晃动本身，按压、挤拢、托起、被衣服勒住时的形状和受力也都能算出来。

仓库里只有球、鼓包、平板这类简单形状，没有角色模型。它也不是 Blender 或 Unity 的插件，而是在 Python 里调用的组件。

如果只想给胸部加上轻量的晃动，不需要显卡的 [NatuPy](https://github.com/mino-minomushi/NatuPy) 更合适。需要连触碰、按压、压扁都算出来的时候，再用这个引擎。

## 安装

需要 Python 3.10 或更高版本。

```bash
git clone https://github.com/jotarozaku-jpg/RRMA_yawaraka.git
cd RRMA_yawaraka
pip install -r requirements.txt
```

## 先跑一下看看

```bash
python examples/press.py
```

把小球压进柔软的鼓包，再松开。第一次运行要准备 GPU 代码，会稍等一会儿。

```
   time    force    dent   volume  min J
  0.50 s   3.25 N  37.0 mm   99.90 %  0.771      ← 正在按压（力、凹陷、体积）
  1.00 s   3.55 N  40.7 mm   99.89 %  0.770
  1.50 s   0.00 N   0.0 mm  100.00 %  0.958      ← 松开之后
```

图片保存在 `out/press.png`。颜色越深，表示离原来的形状越远。

![把小球压进柔软的鼓包再松开](docs/img/press.png)

另外还有三个示例。

| 示例 | 内容 |
|---|---|
| `examples/stiffness.py` | 用不同的软硬夹同一个球 |
| `examples/fibres.py` | 倒挂起来，对比有没有支撑纤维 |
| `examples/cloth.py` | 让布落到柔软的鼓包上 |

![让布落到柔软的鼓包上](docs/img/cloth.png)

## 使用方法

下面的例子让球落到地上，并输出高度和力。把它保存在这个文件夹里运行。

```python
from shapes.build import ball
from yawaraka.sim import Sim, Material, Skin, Collider, IDENTITY

# 1. 做一个柔软的球
E, K = 5000., 150e3                         # 内部的软硬、抗压缩能力（Pa）
sim = Sim(
    ball(.2).soft(),                        # 直径 20 cm 的球
    [Material(E, .5 - E/(6*K), eta=25.)],   # eta：晃动停下来的快慢
    Skin(.0015, 40e3, eta=60.),             # 皮肤的厚度（m）和软硬（Pa）
    colliders=[Collider('plane', (), 4e7, .3, 'floor')],   # 地面。4e7 是接触的硬度，.3 是摩擦系数
)

# 2. 把地面放在球下方 10 cm 处
base, floor = IDENTITY, IDENTITY.copy()
floor[1] = -.2                              # 高度（m）

# 3. 一帧一帧（1/60 秒）往前算，查看形状和力
for i in range(1, 61):
    sim.frame(base, base, [floor], [floor])
    if i % 10 == 0:
        y = sim.surface()[:, 1]
        force = sim.report()['contacts']['floor']['force_N'][1]
        print(f'{i/60:.2f} s   height {1000*(y.max() - y.min()):3.0f} mm   force {abs(force):3.0f} N')
```

```
0.17 s   height 165 mm   force 130 N      ← 落地，被压扁
0.33 s   height 183 mm   force  15 N      ← 弹起来
   …
1.00 s   height 156 mm   force  42 N      ← 逐渐稳定在球的重量（约 41 N）
```

如果要在其他文件夹的程序里使用，请用 `pip install -e .` 安装。

### 输入什么

`sim.frame(底座的起点, 底座的终点, [物体的起点, …], [物体的终点, …])` 会前进一帧。底座是柔软部分所附着的东西，比如骨骼或胸廓。没有附着在任何东西上的球，传入 `IDENTITY` 就行。

位置和朝向用 7 个数表示：`[x, y, z, qx, qy, qz, qw]`。前 3 个是位置（单位 m，y 轴向上），后 4 个是旋转（四元数）。

| 碰过来的物体 | `kind` | `size`（m） |
|---|---|---|
| 平面（地面、墙） | `'plane'` | `()` |
| 球 | `'sphere'` | 半径 |
| 方块、薄板 | `'box'` | `(x, y, z)` 各方向长度的一半 |
| 棍子、手指、手臂 | `'capsule'` | `(半径, 笔直部分长度的一半)` |

加上 `force_limit=12.` 这样的设置，物体最多只会用这么大的力（N）去推。

### 得到什么

| 写法 | 内容 |
|---|---|
| `sim.surface()` | 表面各点的位置（m）。绘制用的三角形在 `sim.body.surf_tri` |
| `sim.report()['contacts'][名称]['force_N']` | 该物体受到的力（N） |
| `sim.report()['contacts'][名称]['max_indent_mm']` | 最深的凹陷（mm） |
| `sim.report()['volume_m3']` | 体积（m³） |
| `sim.report()['min_J']` | 内部被压坏的程度。1 表示没有变形，**小于等于 0 表示内外翻转**，这次的结果不能用 |
| `sim.report()['nan']` | 为 `True` 时，说明计算已经崩溃 |

## 想要某种效果，该改哪里

![每次只改一个参数，从同一高度落下的球](docs/img/params.png)

从同一高度落下的球，每次只改一个参数（上排为小值，下排为大值，同一列是同一瞬间）。K 小的时候，球不会向两边鼓出，而是体积变小。

| 想要的效果 | 改哪里 | 参考值 |
|---|---|---|
| 更软／更硬 | `Material` 的 `E` | 1,000 非常软，10,000 比较结实 |
| 压扁时体积不减少 | 调大 `K`（`nu = .5 - E/(6*K)`） | 150,000 时，压扁 35% 体积损失不到 1% |
| 晃得更久／停得更快 | `Material` 的 `eta` | 越小晃得越久；太大会让计算变慢 |
| 晃得沉重、缓慢 | 调大 `Material` 的 `rho` | 1,000 与水的密度相同 |
| 表面更紧绷 | `Skin` 的 `E` | 上面的例子是 40,000 |
| 一开始就绷紧 | `Skin` 的 `pre` | 0.12 表示预先拉长 12% |
| 防止拉伸过头 | `Skin` 的 `lock` 和 `lock_k` | 0.09～0.15，以及 30 |
| 能在底座上稍微滑动 | `Anchor` 的 `slip_limit` | 可滑动的距离（m），0 为固定 |
| 防止垂得太厉害 | 用 `NetSim(net=…)` 代替 `Sim` | 见下图 |

![有无支撑纤维的对比](docs/img/fibres.png)

如果要在运行途中修改，请使用 `set_material()`、`set_skin()` 等函数。如果返回 `False`，请在下一次 `frame()` 之前调用 `rebuild()`。

## 使用自己的形状

形状用一个「内部为负、外部为正」的式子来表示。比如，横向较长的椭球可以这样做：

```python
from shapes.build import Hexes, join, ellipsoid

shape = lambda p: ellipsoid(p, [0, 0, 0], [.12, .07, .08])   # 中心，以及 x、y、z 方向的半径（m）
grid = Hexes(shape, lambda p: 0*p[:, 0] - 1, [-.14]*3, [.14]*3, .010)   # 范围，以及一格的大小
body = join(grid, shape, None, None).soft()                  # 作为 Sim(…) 的第一个参数传入
```

OBJ、VRM 等模型文件不能直接读取。附着在底座上的形状怎么做、其他工具生成的网格怎么导入，请看[原理和调参技巧](docs/method.zh.md)的第 4 节。

## 遇到问题时

| 现象 | 处理方法 |
|---|---|
| `min_J` 小于等于 0 | 把 `Material` 的 `c` 调到 30～160，或者压得浅一些 |
| 猛烈撞击后 `nan` 变成 `True` | 开始之前调用 `sim.rebuild(sim.dt/2)`，把时间步长减半 |
| 第一次运行时出现缓存文件夹的警告或错误 | 把环境变量 `WARP_CACHE_PATH` 设为路径里只有 ASCII 字符的文件夹（例如 `C:/warp_cache`）。用户名里有中文时可能会遇到 |
| 太慢 | 把格子调大，或者调小 `eta` |

## 算得准不准？

运行 `python tests/run_all.py`，可以和已知答案的问题做对比。24 项有合格标准的测试全部通过（[完整输出](docs/validation.txt)）。

| 测试 | 本引擎 | 理论值 |
|---|---|---|
| 拉伸时的软硬 | 11,999.7 Pa | 12,000 Pa |
| 剪切晃动的快慢 | 5.0147 Hz | 5.0168 Hz |
| 皮肤包裹的球的内压 | 1,982 Pa | 1,977 Pa |
| 带子的张力 | 63.4 N/m | 63.2 N/m |
| 一端固定的梁的弯曲 | 0.307 mm | 0.320 mm |
| 平板压球的力 | 0.446 N | 0.421 N |

最后两项有 4～6% 的偏差。格子越细越接近理论值，不过压球的测试如果扣除与平板的轻微穿插，偏差约为 10%。**没有和人体的实测数据做过对比。**

## 速度

在 RTX 5090 上实测（`python tests/profile_sim.py`）。大于 1 表示比实时更快。

| 形状 | 格子数 | 相对实时的倍数 |
|---|---|---|
| `ball()`（没有接触任何东西的球） | 4,757 | 约 7.8 |
| `plate()`（一直被小球压着的鼓包） | 5,097 | 约 2.1 |
| `dome()`（圆形底座上的隆起） | 3,885 | 约 0.66 |

## 局限

- 夹得太狠时，内部可能会翻转（看 `min_J` 就能知道）
- 物体接触的地方会有极小的穿插
- 又薄又快的物体有可能互相穿过
- 即使参数相同，结果的最后几位也不会完全一致（GPU 每次相加的顺序不同）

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

[MIT](LICENSE)。底层使用 [NVIDIA Warp](https://github.com/NVIDIA/warp)（Apache 2.0）。Warp 不包含在本仓库中，通过 `pip` 安装。
