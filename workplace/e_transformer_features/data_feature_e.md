# maker_data — 特徴量生成

`make_features.py` は、ROGII Wellbore Geology コンペの生データから、
**TVT の "dip 残差" を予測するモデル**向けの特徴量を計算し、well ごとに CSV へ出力する。

---

## 1. 設計方針（なぜこの特徴量か）

train データの実測に基づく（`workplace/CLAUDE.md` の「データが語る核心」参照）。

| 観測事実 | 設計への反映 |
|---|---|
| `delta_TVT ≈ -delta_Z` が分散の **93.7%** を説明 | 幾何ベースライン `baseline_TVT = TVT_anchor − (Z − Z_anchor)` を明示的に引き、**残差 `dip_resid` だけを目的変数**にする |
| GR 欠損率 ≈ **31%** | 系列方向に線形補間 ＋ `gr_missing` フラグを必ず併用 |
| dip は坑井内で空間変化（XY 一定 dip では R²≈0.33） | XY だけでなく **GR↔typewell 照合** の手がかりを残す |
| PS 以前（中央値 **25%**）は自分の GR と正解 TVT が揃う | `known_dip_resid` として残し、**自己較正**に使えるようにする |
| `delta_MD` は常に 1.0（1ft 等間隔） | 特徴から除外。`MD` は位置インデックスとしてのみ保持 |

> **重要**: `Z` は test でも与えられるため、`baseline_TVT` は test でも誤差ゼロで計算できる。
> モデルは raw TVT（~10000 スケール）ではなく、**0 中心・小スケールの `dip_resid`** を学習する。

---

## 2. 入出力

### 入力
```
data_rogii/{train,test}/{well_id}__horizontal_well.csv
data_rogii/{train,test}/{well_id}__typewell.csv
```

### 出力
```
data_rogii/features/
├── train/
│   ├── horizontal/{well_id}__horizontal.csv   # 1 well = 1 ファイル
│   └── typewell/{well_id}__typewell.csv
├── test/
│   ├── horizontal/{well_id}__horizontal.csv
│   └── typewell/{well_id}__typewell.csv
├── well_summary.csv      # well ごとの要約（PS 位置・欠損率・GR 正規化スタッツ等）
└── geology_vocab.json    # Geology 名 → 整数 id の対応表
```

> `data_rogii/features/` は生成物。リポジトリにはコミットしない想定。

---

## 3. 出力カラム

### horizontal（`{well_id}__horizontal.csv`）

| カラム | 区分 | 説明 |
|---|---|---|
| `well_id`, `row_idx`, `id` | 識別 | `id = {well_id}_{row_idx}`（提出 ID と同形式） |
| `MD`, `X`, `Y`, `Z` | 生 | 参照用の生座標。**モデル入力には相対化列を使う** |
| `MD_rel`, `X_rel`, `Y_rel`, `Z_rel` | ① 幾何 | アンカー（PS 直前）基準の相対座標 |
| `dMD`, `dX`, `dY`, `dZ` | ① 幾何 | 1 ステップ変位 |
| `dxy` | ① 幾何 | 水平変位の大きさ `√(dX²+dY²)` |
| `inc` | ① 幾何 | inclination `dZ/dMD`（垂直成分） |
| `az_sin`, `az_cos` | ① 幾何 | 進行方位 `atan2(dY,dX)` の sin/cos（dip の方向性） |
| `cum_dxy` | ① 幾何 | アンカーからの累積水平距離（**累積 dip を駆動**） |
| `GR_raw` | ② GR | 元の GR（欠損は空） |
| `GR` | ② GR | 補完後 GR（線形補間＋端 ffill/bfill） |
| `gr_missing` | ② GR | 欠損フラグ（1=補完値） |
| `gr_norm` | ② GR | 正規化 GR（horizontal＋typewell プールの平均/標準偏差。**両ファイル共通スケール**） |
| `dGR` | ② GR | GR の 1 ステップ差分 |
| `GR_smooth` | ② GR | 移動平均（窓 11、中央寄せ） |
| `tw_tvt_nn1`, `tw_tvt_nn2` | ③ クロス | GR が最も近い typewell の TVT（上位 2 候補）。"GR projection on TVT track" の簡易版 |
| `tw_gr_nn1` | ③ クロス | 上記 nn1 にマッチした typewell GR（診断用） |
| `is_known` | ④ PS | PS 以前=1（TVT_input あり） |
| `mask_flag` | ④ PS | 予測対象=1（PS 以降）。`is_known` の補数 |
| `ps_idx` | ④ PS | この well の PS 行インデックス（全行同値） |
| `TVT_input` | ④ PS | PS までの既知 TVT（以降は空） |
| `baseline_TVT` | ④ PS | 幾何ベースライン `TVT_anchor − (Z − Z_anchor)`。train/test 共通 |
| `known_dip_resid` | ④ PS | `TVT_input − baseline_TVT`。**PS 以前のみ＝自己較正シグナル**（test でも利用可） |
| `TVT` | 🎯 目的(train) | 正解 TVT（test は空） |
| `dip_resid` | 🎯 **主目的変数**(train) | `TVT − baseline_TVT`。これを予測する（test は空） |
| `dTVT` | 🎯 目的(train) | `TVT` の 1 ステップ差分（test は空） |
| `dip_resid_step` | 🎯 目的(train) | 1 ステップ dip `dTVT + dZ`（test は空） |

> test では目的変数 4 列（`TVT`,`dip_resid`,`dTVT`,`dip_resid_step`）は空（NaN）。
> スキーマを train と揃えるため列自体は残してある。

### typewell（`{well_id}__typewell.csv`）

| カラム | 説明 |
|---|---|
| `well_id`, `tw_idx` | 識別 |
| `TVT` | true vertical thickness（垂直坑井の深さ） |
| `GR_raw`, `GR`, `gr_missing` | GR（生 / 補完 / 欠損フラグ） |
| `gr_norm` | 正規化 GR（horizontal と**同一スケール** → cross-attention 照合に直接使える） |
| `dTVT` | TVT 間隔（≈0.5 ft） |
| `dGR` | GR 差分 |
| `dGR_dTVT` | GR の TVT 感度 `dGR/dTVT`（GR→TVT 変換の局所勾配） |
| `GR_smooth` | 移動平均（窓 11） |
| `Geology` | 地質層名（生文字列） |
| `geology_id` | 整数 id（`geology_vocab.json`。空欄は -1） |

---

## 4. 使い方

```bash
# train + test 全件（既定）
uv run python maker_data/make_features.py

# test のみ
uv run python maker_data/make_features.py --split test

# 動作確認（先頭 5 well だけ）
uv run python maker_data/make_features.py --limit 5

# GR 最近傍 typewell マッチ（③）を省略して高速化
uv run python maker_data/make_features.py --no-match
```

---

## 5. モデル側での想定利用

1. **入力**: horizontal の ①②③④ 列（`*_rel`, `gr_norm`, `cum_dxy`, `az_*`, `tw_tvt_nn*`, `mask_flag`, `known_dip_resid` 等）を query 系列、typewell の `gr_norm`/`TVT`/`dGR_dTVT`/`geology_id` を cross-attention の memory に。
2. **目的変数**: `dip_resid`（PS 以降、`mask_flag==1` の位置のみで損失）。
3. **再構成**: 予測 `dip_resid` に `baseline_TVT` を足して最終 TVT。
   提出は `id` 列と最終 TVT を対応させる。
4. **ドリフト対策**: `dip_resid` を絶対値で予測（各点で再アンカー）するか、
   再構成した絶対 TVT に対する系列 RMSE で学習する。

---

## 6. 既知の注意点

- **train 専用列は入力に使えない**: `TVT` と地層トップ列（`ANCC` 等）は test に無い。
  → 入力にせず、目的変数 / 補助損失としてのみ使う。
- 生座標 `X,Y`（数百万）`Z`（約 -8700）は**そのまま入力しない**。`*_rel` か `d*` を使う。
- `gr_norm` は horizontal と typewell で同一スケール。GR 照合は正規化後の値で行うこと。
