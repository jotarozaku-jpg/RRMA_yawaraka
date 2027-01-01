# RRMA_yawaraka

**日本語** ｜ [English](README.en.md) ｜ [简体中文](README.zh.md)

やわらかい物の動きを GPU で計算する、小さな物理エンジンです。押す、挟む、揺らす、吊るす。その結果の形と力を、見た目合わせではなく有限要素法で出します。

![やわらかい山に玉を押しつけて離す](docs/img/press.png)

色が濃い所ほど、元の形から大きく動いています。

もともとは、二次元キャラクターの体のやわらかさ（胸や衣装の動き）を計算で出すために作りました。ここに入っている見本は、玉・山・板などの単純な形だけです。キャラクターのモデルは含みません。

## できること

- **中身**：六面体の有限要素。体積をほぼ保ったまま大きく変形します
- **皮**：張りのある薄い膜。ある伸びから急に硬くなる設定もできます
- **留め方**：土台に固定する、決めた距離だけ滑らせる
- **当たり**：球・箱・カプセル・平面。摩擦があり、押す力の上限も決められます。自分どうしの当たりもあります
- **重ねる物**：締めつける帯、体の上の布
- **交差する繊維**（`NetSim`）：伸びたときだけ支えます。とてもやわらかい物が垂れすぎるのを防ぎます
- **数値**：力、へこみ、体積、エネルギー、要素のつぶれ具合を、いつでも取り出せます

## 動かす

NVIDIA の GPU が必要です。CPU では動きません。Python は 3.10 以上です。確認した環境は Windows 11・Python 3.10・Warp 1.19.0・RTX 5090 だけです。

```
git clone https://github.com/jotarozaku-jpg/RRMA_yawaraka.git
cd RRMA_yawaraka
pip install -r requirements.txt
python examples/press.py
```

初回は GPU 用のコードを作るので、少し待ちます。図は `out/` に保存されます。別のフォルダのプログラムから使うときは、`pip install -e .` で入れてください。

保存先についての警告が出て GPU 用のコードを作れないときは、環境変数 `WARP_CACHE_PATH` に、半角の英数字と記号だけのフォルダ（例：`C:/warp_cache`）を指定してください。ユーザー名に日本語が入っていると起こることがあります。

| 見本 | 内容 |
|---|---|
| `examples/press.py` | やわらかい山に玉を押しつけて離す（上の図） |
| `examples/stiffness.py` | 同じ玉を、硬さを変えて挟む |
| `examples/fibres.py` | 逆さに吊るして、繊維のあるなしを比べる |
| `examples/cloth.py` | やわらかい山に布を落とす |

![布を落とす](docs/img/cloth.png)

## いちばん短い例

```python
from shapes.build import ball
from yawaraka.sim import Sim, Material, Skin, Collider, IDENTITY

E, K = 3000., 150e3                                  # 中身の硬さ、縮みにくさ（Pa）
sim = Sim(ball(.2).soft(),                           # 直径 20 cm の玉
          [Material(E, .5 - E/(6*K), eta=25.)],
          Skin(.0015, 40e3, eta=60.),
          colliders=[Collider('plane', (), 4e7, .3, 'floor')])   # 当たりの硬さ（Pa/m）、摩擦

floor = IDENTITY.copy()
floor[1] = -.101                                     # 床の高さ（m、y が上）。並びは x, y, z と四元数 x, y, z, w
for _ in range(120):                                 # 1/60 秒 × 120
    sim.frame(IDENTITY, IDENTITY, [floor], [floor])  # 土台の始めと終わり、当たる物の始めと終わり

print(sim.surface().shape, sim.report())
```

## おもなつまみ

![硬さと縮みにくさの比べ](docs/img/stiffness.png)

直径 20 cm の玉を 35% つぶしたときの図です。右端は、左から 2 番目の玉の縮みにくさ K だけを下げたものです。体積が 91.5% まで減っています。

| つまみ | 意味 | 目安 |
|---|---|---|
| `Material.E` | 中身の硬さ（Pa） | 1,000 でとてもやわらかい、10,000 でしっかり |
| `Material.nu` | 縮みにくさ。`.5 - E/(6*K)` で決める | K = 150,000 で、上の図の体積の減りは 1% 未満 |
| `Material.eta` | おさまりの早さ（Pa·s） | 大きいほど早く止まる。ただし計算は遅くなる |
| `Material.c` | 要素の角だけがつぶれるのを防ぐ力 | 既定は 5。強く押して裏返るなら 30〜160 |
| `Skin.E` | 皮の硬さ（Pa） | 上の例では 40,000 |
| `Skin.pre` | 皮をはじめからどれだけ伸ばして張っておくか | 0.12 なら 12% |
| `Skin.lock` | 皮が急に硬くなり始める伸び（`pre` も含む） | 0.09〜0.15 |
| `Skin.lock_k` | そこから足される硬さ（`E` の何倍か） | 既定の 0 では働かない。例：30 |
| `Anchor.slip_limit` | 土台の上を滑れる距離（m） | 0 なら固定 |
| `NetSim(net=…)` | 交差する繊維の硬さ（Pa） | 下の図 |

![繊維のあるなし](docs/img/fibres.png)

`set_material()` や `set_skin()` など、設定を変える関数が `False` を返したら、次の `frame()` の前に `rebuild()` を呼んでください。時間の刻みを細かくする必要がある、という合図です。

## 合っているかの確認

`python tests/run_all.py` で、理論値や、同じ式をもっと単純に書いた版と比べます。設定や姿勢を途中で変えたときの動きも試します。公開時点で、合否のある 24 件はすべて合格です（ほかに速さの計測が 1 件）。全部の出力は [docs/validation.txt](docs/validation.txt) にあります。

| 試験 | 計算 | 理論 |
|---|---|---|
| 引っ張りの硬さ | 11,999.7 Pa | 12,000 Pa |
| 揺れの速さ（せん断） | 5.0147 Hz | 5.0168 Hz |
| 片持ちばりのたわみ（いちばん細かい網） | 0.307 mm | 0.320 mm |
| 球を平面で押す力（いちばん細かい網） | 0.446 N | 0.421 N |
| 皮に包まれた玉の内圧 | 1,982 Pa | 1,977 Pa |
| 帯の張力 | 63.4 N/m | 63.2 N/m |

はりと球は網を細かくするほど理論に近づきますが、いちばん細かい網でも 4〜6% ずれます。球のほうは、平面へのめり込みを差し引いて比べると、ずれは約 10% です。

## 速さ

RTX 5090 での実測です（`python tests/profile_sim.py`）。1 より大きければ、実際の時間より速く計算できています。

| 形 | 要素 | 1/60 秒あたりの刻み | 実時間の何倍か |
|---|---|---|---|
| `ball()`（中身と皮。留めも当たりもなし） | 4,757 | 123 | 約 7.8 |
| `plate()`（玉を押しつけたまま） | 5,097 | 309 | 約 2.1 |
| `dome()` | 3,885 | 1,272 | 約 0.66 |

刻みの数は、いちばん小さくてゆがんだ要素でほぼ決まります。

## 苦手なこと

- 強く挟みすぎると、要素が裏返ることがあります。`report()["min_J"]` が 0 以下なら、その結果は信用しないでください
- 当たりはばねで押し返す方式なので、わずかにめり込みます
- 速く動く薄い物どうしのすり抜けは、防ぎきれません
- GPU の足し算の順番が毎回変わるので、結果は最後の数桁まで一致しません
- 映像や CG づくり向けです。ほかの用途は考えていません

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

[MIT](LICENSE)。計算の土台に [NVIDIA Warp](https://github.com/NVIDIA/warp)（Apache 2.0）を使っています。Warp はこのリポジトリには含まれず、`pip` で入ります。
