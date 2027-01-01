# RRMA_yawaraka

[日本語](README.md) ｜ [English](README.en.md) ｜ **简体中文**

一个用 GPU 计算柔软物体如何变形和运动的小型物理引擎。按压、夹紧、晃动、悬挂，形状和受力都由有限元法算出来，而不是手工调出来的动画。「yawaraka」是日语「柔软」的意思。

![把小球压进柔软的鼓包再松开](docs/img/press.png)

颜色越深，表示离原来的形状越远。

最初是为了计算二次元角色身体的柔软感（胸部和服装的运动）而写的。仓库里的示例只有球、鼓包、平板这类简单形状，不包含任何角色模型。

## 功能

- **内部**：六面体有限元，大幅变形时体积也基本不变
- **皮肤**：带张力的薄膜，可以设置成拉伸到一定程度后迅速变硬
- **固定方式**：固定在底座上，或者允许在底座上滑动一段距离
- **接触**：球、盒、胶囊、平面，带摩擦，可以限制推力上限；也支持自身之间的接触
- **外层**：会收紧的带子，以及盖在身体上的布料
- **交叉纤维**（`NetSim`）：只在拉伸时起作用，防止特别软的物体垂得太厉害
- **数据**：随时读取力、凹陷深度、体积、能量和单元的变形程度

## 运行

需要 NVIDIA 显卡，不支持纯 CPU 运行。Python 需要 3.10 或更高版本。目前只在一套环境上测试过：Windows 11、Python 3.10、Warp 1.19.0、RTX 5090。

```
git clone https://github.com/jotarozaku-jpg/RRMA_yawaraka.git
cd RRMA_yawaraka
pip install -r requirements.txt
python examples/press.py
```

第一次运行要编译 GPU 代码，会稍慢一些。图片保存在 `out/`。如果要在其他文件夹的程序里使用，请用 `pip install -e .` 安装。

如果出现警告，提示无法在缓存文件夹里编译 GPU 代码，请把环境变量 `WARP_CACHE_PATH` 设为路径里只有 ASCII 字符（英文字母、数字和符号）的文件夹（例如 `C:/warp_cache`）。用户名里有中文时可能会遇到这种情况。

| 示例 | 内容 |
|---|---|
| `examples/press.py` | 把小球压进柔软的鼓包再松开（上图） |
| `examples/stiffness.py` | 用不同的材质夹同一个球 |
| `examples/fibres.py` | 倒挂起来，对比有没有纤维 |
| `examples/cloth.py` | 让布落到柔软的鼓包上 |

![让布落到柔软的鼓包上](docs/img/cloth.png)

## 最短的例子

```python
from shapes.build import ball
from yawaraka.sim import Sim, Material, Skin, Collider, IDENTITY

E, K = 3000., 150e3                                  # 内部的弹性模量、体积模量（Pa）
sim = Sim(ball(.2).soft(),                           # 直径 20 cm 的球
          [Material(E, .5 - E/(6*K), eta=25.)],
          Skin(.0015, 40e3, eta=60.),
          colliders=[Collider('plane', (), 4e7, .3, 'floor')])   # 接触刚度（Pa/m）、摩擦系数

floor = IDENTITY.copy()
floor[1] = -.101                                     # 地面高度（m，y 轴向上）。姿态的顺序是 x, y, z 加四元数 x, y, z, w
for _ in range(120):                                 # 1/60 秒 × 120
    sim.frame(IDENTITY, IDENTITY, [floor], [floor])  # 底座的起点和终点，接触物的起点和终点

print(sim.surface().shape, sim.report())
```

## 主要参数

![弹性模量和体积模量的对比](docs/img/stiffness.png)

把直径 20 cm 的球压扁 35%。最右边是把左数第二个球的体积模量 K（抗压缩能力）调低的结果，体积掉到了 91.5%。

| 参数 | 含义 | 参考值 |
|---|---|---|
| `Material.E` | 内部的弹性模量（Pa） | 1,000 非常软，10,000 比较结实 |
| `Material.nu` | 抗压缩能力，用 `.5 - E/(6*K)` 计算 | K = 150,000 时，上图的体积损失不到 1% |
| `Material.eta` | 停下来的快慢（Pa·s） | 越大停得越快，但计算会变慢 |
| `Material.c` | 防止单元的一角被压塌 | 默认 5；用力按压时如果单元翻转，可以调到 30～160 |
| `Skin.E` | 皮肤的弹性模量（Pa） | 上面的例子是 40,000 |
| `Skin.pre` | 一开始就把皮肤拉长多少，使它绷紧 | 0.12 表示 12% |
| `Skin.lock` | 应变达到多少时开始迅速变硬（包含 `pre`） | 0.09～0.15 |
| `Skin.lock_k` | 超过之后增加的模量（`E` 的倍数） | 默认 0，不起作用；例如 30 |
| `Anchor.slip_limit` | 固定点在底座上可以滑动的距离（m） | 0 为固定 |
| `NetSim(net=…)` | 交叉纤维的模量（Pa） | 见下图 |

![有无纤维的对比](docs/img/fibres.png)

`set_material()`、`set_skin()` 这类修改参数的函数如果返回 `False`，请在下一次 `frame()` 之前调用 `rebuild()`。这表示需要更小的时间步长。

## 算得准不准

运行 `python tests/run_all.py`，会把结果和理论值，或者同一套公式的简化写法做对比，也会检查中途改变参数和姿态时的表现。发布时，24 项有合格标准的测试全部通过（另有 1 项只测速度）。完整输出见 [docs/validation.txt](docs/validation.txt)。

| 测试 | 计算值 | 理论值 |
|---|---|---|
| 拉伸模量 | 11,999.7 Pa | 12,000 Pa |
| 剪切振动频率 | 5.0147 Hz | 5.0168 Hz |
| 悬臂梁的挠度（最细网格） | 0.307 mm | 0.320 mm |
| 平面压球的力（最细网格） | 0.446 N | 0.421 N |
| 皮肤包裹的球的内压 | 1,982 Pa | 1,977 Pa |
| 带子的张力 | 63.4 N/m | 63.2 N/m |

梁和球的结果会随着网格变细而接近理论值，不过在最细的网格上仍有 4～6% 的偏差。压球的测试如果扣除与平面的穿插量，偏差约为 10%。

## 速度

在 RTX 5090 上实测（`python tests/profile_sim.py`）。大于 1 表示比实时更快。

| 形状 | 单元数 | 每 1/60 秒的步数 | 相对实时的倍数 |
|---|---|---|---|
| `ball()`（内部和皮肤，没有固定和接触） | 4,757 | 123 | 约 7.8 |
| `plate()`（保持小球压入） | 5,097 | 309 | 约 2.1 |
| `dome()` | 3,885 | 1,272 | 约 0.66 |

步数基本由最小、最歪的那个单元决定。

## 局限

- 夹得太狠时单元可能会翻转。如果 `report()["min_J"]` 小于等于 0，这次的结果就不可信
- 接触是用弹簧推开的，所以会有极小的穿插
- 又薄又快的物体有可能互相穿过
- GPU 每次相加的顺序不同，所以结果的最后几位不会完全一致
- 主要面向动画和 CG 制作，没有考虑其他用途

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
