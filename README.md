# RRMA_yawaraka

**やわらかい物を、押す・挟む・ひねる・揺らす。GPU で動く小さな物理エンジン**

![落とした玉、ひねった玉、ガラスで押した玉](docs/img/banner.png)

左から、落とす・ひねる・ガラスで押す。橙は皮が伸びた所、緑はガラスに触れている所です。計算はこのエンジンで、絵は three.js で描いています。

やわらかい物の硬さを決めて、当てる物の動きを渡すと、1コマごとの**形**と、そこにかかる**力**が返ってきます。揺れを手で付けるのではなく、有限要素法（FEM）で毎コマ計算します。

[English](README.en.md) · [简体中文](README.zh.md) · [しくみと調整のこつ](docs/method.ja.md)

- 押した所がへこみ、そのぶんほかの所がふくらむ。離すと元の形に戻る
- 硬さ、縮みにくさ、揺れのおさまり方、皮の張りを、数字で変えられる
- 布をかぶせる、帯で締める、逆さに吊るすこともできる
- 直径 20 cm の玉で、実際の時間の約 7.8 倍の速さ（RTX 5090）

> **NVIDIA の GPU が必要です。** CPU では動きません。
> 試した環境は Windows 11・Python 3.10・Warp 1.19.0・RTX 5090 だけです。

## 何に使うもの？

二次元キャラクターの体のやわらかさ（胸や服の動き）を計算で出すために作りました。映像や CG づくり向けです。

いわゆる**乳揺れシミュレーター**として使えます。揺れだけでなく、押しつける・寄せる・持ち上げる・服で締めつけるところまで、形と力を計算します。

入っている形は、玉・山・板などの単純なものだけです。キャラクターのモデルは入っていません。Blender や Unity のアドオンでもなく、Python から使う部品です。

胸の揺れだけを軽く付けたいなら、GPU のいらない [NatuPy](https://github.com/mino-minomushi/NatuPy) が向いています。こちらは、触る・押す・つぶすところまで計算したいとき用です。

## 入れ方

Python 3.10 以上で、次のとおりに打ちます。

```bash
git clone https://github.com/jotarozaku-jpg/RRMA_yawaraka.git
cd RRMA_yawaraka
pip install -r requirements.txt
```

## まず動かしてみる

```bash
python examples/press.py
```

やわらかい山に玉を押しつけて、離します。最初の1回だけ、GPU 用の準備で少し待ちます。

```
   time    force    dent   volume  min J
  0.50 s   3.25 N  37.0 mm   99.90 %  0.771      ← 押している（力・へこみ・体積）
  1.00 s   3.55 N  40.7 mm   99.89 %  0.770
  1.50 s   0.00 N   0.0 mm  100.00 %  0.958      ← 離したあと
```

図は `out/press.png` に保存されます。色が濃い所ほど、元の形から大きく動いています。

![やわらかい山に玉を押しつけて離す](docs/img/press.png)

見本はほかに 3 つあります。

| 見本 | 内容 |
|---|---|
| `examples/stiffness.py` | 同じ玉を、硬さを変えて挟む |
| `examples/fibres.py` | 逆さに吊るして、支えの繊維のあるなしを比べる |
| `examples/cloth.py` | やわらかい山に布を落とす |

![布を落とす](docs/img/cloth.png)

## 使い方

玉を床に落として、高さと力を見る例です。このフォルダの中に保存して動かします。

```python
from shapes.build import ball
from yawaraka.sim import Sim, Material, Skin, Collider, IDENTITY

# 1. やわらかい玉を作る
E, K = 5000., 150e3                         # 中身の硬さ、縮みにくさ（Pa）
sim = Sim(
    ball(.2).soft(),                        # 直径 20 cm の玉
    [Material(E, .5 - E/(6*K), eta=25.)],   # eta は、揺れのおさまりの早さ
    Skin(.0015, 40e3, eta=60.),             # 皮の厚さ（m）、硬さ（Pa）
    colliders=[Collider('plane', (), 4e7, .3, 'floor')],   # 床。4e7 は当たりの硬さ、.3 は摩擦
)

# 2. 床を、玉の下 10 cm に置く
base, floor = IDENTITY, IDENTITY.copy()
floor[1] = -.2                              # 高さ（m）

# 3. 1コマ（1/60 秒）ずつ進めて、形と力を見る
for i in range(1, 61):
    sim.frame(base, base, [floor], [floor])
    if i % 10 == 0:
        y = sim.surface()[:, 1]
        force = sim.report()['contacts']['floor']['force_N'][1]
        print(f'{i/60:.2f} s   height {1000*(y.max() - y.min()):3.0f} mm   force {abs(force):3.0f} N')
```

```
0.17 s   height 165 mm   force 130 N      ← 落ちてつぶれる
0.33 s   height 183 mm   force  15 N      ← はね返る
   …
1.00 s   height 156 mm   force  42 N      ← 玉の重さ（約 41 N）に落ち着いていく
```

ほかのフォルダのプログラムから使うときは、`pip install -e .` で入れてください。

### 渡すもの

`sim.frame(土台の始め, 土台の終わり, [当てる物の始め …], [当てる物の終わり …])` で、1コマ進みます。土台は、やわらかい物が付いている側（体なら骨や胸郭）です。付いていない玉では `IDENTITY` のままにします。

位置と向きは、`[x, y, z, qx, qy, qz, qw]` の 7 つの数です。前の 3 つが位置（m、y が上）、後ろの 4 つが回転（四元数）です。

| 当てる物 | `kind` | `size`（m） |
|---|---|---|
| 平らな面（床や壁） | `'plane'` | `()` |
| 球 | `'sphere'` | 半径 |
| 箱、薄い板 | `'box'` | `(x, y, z)` それぞれの半分の長さ |
| 棒、指、腕 | `'capsule'` | `(半径, まっすぐな部分の半分の長さ)` |

`force_limit=12.` のように付けると、その力（N）までしか押さなくなります。

### 返ってくるもの

| 書き方 | 中身 |
|---|---|
| `sim.surface()` | 表面の点の位置（m）。描くときの三角形は `sim.body.surf_tri` |
| `sim.report()['contacts'][名前]['force_N']` | その物が受けた力（N） |
| `sim.report()['contacts'][名前]['max_indent_mm']` | いちばん深いへこみ（mm） |
| `sim.report()['volume_m3']` | 体積（m³） |
| `sim.report()['min_J']` | 中身のつぶれ具合。1 がそのまま、**0 以下は裏返り**で、その結果は使えません |
| `sim.report()['nan']` | `True` なら、計算が壊れています |

## こうしたいときは、ここを変える

![つまみを1つずつ変えて、同じ高さから落とした玉](docs/img/params.png)

同じ高さから落とした玉です。つまみを 1 つだけ変えています（上が小さい値、下が大きい値。列ごとに同じ瞬間）。K が小さいと、横へふくらまずに体積が減ります。

| こうしたい | 変える所 | 目安 |
|---|---|---|
| やわらかく／硬く | `Material` の `E` | 1,000 でとてもやわらかい、10,000 でしっかり |
| つぶしても体積を減らさない | `K` を上げる（`nu = .5 - E/(6*K)`） | 150,000 なら、35% つぶして減りは 1% 未満 |
| 長く揺らす／早く止める | `Material` の `eta` | 小さいほど長く揺れる。大きいと計算が遅くなる |
| 重く、ゆっくり揺らす | `Material` の `rho` を上げる | 1,000 が水と同じ重さ |
| 表面を張らせる | `Skin` の `E` | 使い方の例では 40,000 |
| はじめから張っておく | `Skin` の `pre` | 0.12 なら 12% 伸ばした状態 |
| 伸びすぎを止める | `Skin` の `lock` と `lock_k` | 0.09〜0.15 と 30 |
| 土台の上を少し滑らせる | `Anchor` の `slip_limit` | 滑れる距離（m）。0 なら固定 |
| 垂れすぎを止める | `Sim` の代わりに `NetSim(net=…)` | 下の図 |

![支えの繊維のあるなし](docs/img/fibres.png)

動かしている途中で変えるときは `set_material()` や `set_skin()` を使います。`False` が返ったら、次の `frame()` の前に `rebuild()` を呼んでください。

## 自分の形で使う

形は「中ならマイナス、外ならプラス」を返す式で書きます。たとえば、横長の楕円の玉はこう作ります。

```python
from shapes.build import Hexes, join, ellipsoid

shape = lambda p: ellipsoid(p, [0, 0, 0], [.12, .07, .08])   # 中心と、x・y・z の半径（m）
grid = Hexes(shape, lambda p: 0*p[:, 0] - 1, [-.14]*3, [.14]*3, .010)   # 範囲と、1マスの大きさ
body = join(grid, shape, None, None).soft()                  # これを Sim(…) の最初に渡す
```

OBJ や VRM などのモデルは、そのままでは読めません。土台に付いた形の作り方や、ほかの道具で作った網の入れ方は、[しくみと調整のこつ](docs/method.ja.md)の 4 章にあります。

## 困ったとき

| こうなった | こうする |
|---|---|
| `min_J` が 0 以下になった | `Material` の `c` を 30〜160 に上げる。押し込む深さを浅くする |
| 勢いよくぶつけたら `nan` が `True` になった | `sim.rebuild(sim.dt/2)` で、時間の刻みを半分にしてから始める |
| 最初の準備で、保存先の警告やエラーが出た | 環境変数 `WARP_CACHE_PATH` に、半角英数字だけのフォルダ（例：`C:/warp_cache`）を指定する。ユーザー名が日本語だと起こることがあります |
| 遅い | 1マスを大きくする、`eta` を下げる |

## どのくらい合っている？

`python tests/run_all.py` で、答えの分かっている問題と比べられます。合否のある 24 件は、すべて合格です（[全部の結果](docs/validation.txt)）。

| 試験 | このエンジン | 理論 |
|---|---|---|
| 引っ張りの硬さ | 11,999.7 Pa | 12,000 Pa |
| 揺れの速さ | 5.0147 Hz | 5.0168 Hz |
| 皮に包まれた玉の内圧 | 1,982 Pa | 1,977 Pa |
| 帯の張力 | 63.4 N/m | 63.2 N/m |
| 片側を留めた棒のたわみ | 0.307 mm | 0.320 mm |
| 球を平らな板で押す力 | 0.446 N | 0.421 N |

最後の 2 つは 4〜6% ずれています。マスを細かくするほど理論に近づきますが、球のほうは、板へのわずかなめり込みを差し引いて比べると約 10% のずれです。**人の体で測った値とは比べていません。**

## 速さ

RTX 5090 での実測です（`python tests/profile_sim.py`）。1 より大きければ、実際の時間より速く計算できています。

| 形 | マスの数 | 実際の時間の何倍か |
|---|---|---|
| `ball()`（何にも触れていない玉） | 4,757 | 約 7.8 |
| `plate()`（玉を押しつけたままの山） | 5,097 | 約 2.1 |
| `dome()`（丸い土台の上のふくらみ） | 3,885 | 約 0.66 |

## 苦手なこと

- 強く挟みすぎると、中身が裏返ることがあります（`min_J` で分かります）
- 当てた物には、わずかにめり込みます
- 速く動く薄い物どうしは、すり抜けることがあります
- 同じ設定でも、結果は最後の数桁まで一致しません（GPU の足し算の順番が毎回変わるため）

## 参考にしたもの

リポジトリ

- [NVIDIA/warp](https://github.com/NVIDIA/warp)
- [mino-minomushi/NatuPy](https://github.com/mino-minomushi/NatuPy)

X

- [@noburin_0000](https://x.com/noburin_0000)（ノブりん）
- [@1w7g0](https://x.com/1w7g0)（ハライト）
- [@nagi_aiwatch](https://x.com/nagi_aiwatch)（ナギ）
- [@GMstudent016](https://x.com/GMstudent016)（メダマン）
- [@mitten29292](https://x.com/mitten29292)（みとん）
- [@Layla_3D](https://x.com/Layla_3D)（Layla）

## ライセンス

[MIT](LICENSE)。土台に [NVIDIA Warp](https://github.com/NVIDIA/warp)（Apache 2.0）を使っています。Warp はこのリポジトリには入っておらず、`pip` で入ります。
