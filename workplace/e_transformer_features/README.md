# e_transformer_features — dip 残差 Transformer

`maker_data/make_features.py` が出力した特徴量（`data_rogii/features/`）を学習し、
水平坑井の TVT を予測する Cross-Attention Transformer。

予測対象は raw TVT ではなく **dip 残差**（`dip_resid = TVT − baseline_TVT`）。
さらに窓ごとに**アンカー `a` 基準の相対 dip** `dip_rel(t) = dip_resid(t) − dip_resid(a)` を予測し、
`TVT = baseline_TVT + dip_resid(a) + 予測dip_rel` で復元する。設計の根拠は `../CLAUDE.md` を参照。

---

## ファイル構成

| ファイル | 役割 |
|---|---|
| `model.py` | `WellDipTransformer`（typewell encoder → cross-attention decoder）＋ `PositionalEncoding` |
| `dataset.py` | 再アンカー＋ランダム窓の `WindowDataset` / `collate_fn` / RAM プリロード / 正規化スタッツ |
| `train.py` | 学習ループ・検証・推論（提出生成）の実行スクリプト |

生成物（`.gitignore` 済み）: `best_model.pt`, `submission.csv`, `val_wells.json`, `feature_stats.json`

---

## モデル構成

```
 typewell memory [gr_norm, dGR_dTVT, gr_smooth, TVT_rel]   horizontal query [15次元]
        │                                                          │
   typewell_proj → PosEnc                                   horiz_proj → PosEnc
        │                                                          │
   TransformerEncoder (self-attn, 2層, norm_first)                 │
        │                                                          ▼
        └────────────── cross-attn ──────────────→  TransformerDecoder (4層)
                                                            │
                                                  LayerNorm → Linear(d_model→1)
                                                            │
                                                  予測 dip_rel (B, T_h)
```

### horizontal 入力（15次元, `dataset.build_window`）
| # | 特徴 | # | 特徴 |
|--|--|--|--|
| 0–3 | X_rel, Y_rel, Z_rel, cum_dxy（アンカー相対・正規化） | 8 | gr_missing |
| 4–5 | az_sin, az_cos | 9–10 | dGR, GR_smooth |
| 6 | dZ | 11–12 | typewell 最近傍候補 dip（nn1/nn2） |
| 7 | gr_norm | 13–14 | dip_ctx（既知dip）, mask_flag |

### typewell 入力（4次元）
`gr_norm`, `dGR_dTVT`, `GR_smooth`, `TVT_rel`（アンカー深さ基準）

---

## 主要ハイパーパラメータ（`train.py` の `Config`、RTX 3050 8GB 向け）

| 項目 | 値 | 項目 | 値 |
|---|---|---|---|
| 窓長 L | 1536 | d_model | 192 |
| typewell 上限 | 1024 | nhead | 8 |
| batch | 4（×累積4＝実効16) | enc / dec 層 | 2 / 4 |
| AMP | bf16 | ffn | 512 |
| optimizer | AdamW(1e-3, wd1e-4) | scheduler | warmup→cosine |
| 損失 | masked MSE（mask_flag==1のみ） | early stop | patience 6 |

- **正規化**: GR は make_features 側で per-well 済み（gr_norm）。非 GR は固定スケール
  （POS=1000, Z=100, TVT=1000, DIP=100 ft）＋ dZ/dGR/dGR_dTVT は train 全体の global std（`feature_stats.json`）。
- **検証**: 坑井単位 8:2 分割（`val_wells.json` に保存、行単位リーク防止）。真の PS をアンカーにした決定的窓で評価。
- **RAM プリロード**: 全 train 特徴を numpy 配列で常駐（epoch ごとの CSV 再読込を回避）。

---

## 使い方

```bash
# 動作確認（40 well・2 epoch、数分）
uv run python e_transformer_features/train.py --limit 40 --epochs 2

# フル学習
uv run python e_transformer_features/train.py

# 推論 → submission.csv 生成（学習済み best_model.pt を使用）
uv run python e_transformer_features/train.py --mode predict
```

主なオプション: `--epochs N` `--batch-size N` `--L N` `--no-amp` `--limit N`

---

## 検証指標の読み方

- `val_rmse` … 検証窓（PS から L−256 点先まで）の **再構成 TVT の RMSE(ft)**。`dip_rel` の
  RMSE = TVT の RMSE（baseline は定数のため厳密一致）。
- `baseline` … 同じ窓で「dip_rel=0」（幾何ベースラインのみ）とした場合の RMSE(ft)。
  **モデルがこの値を下回れば、幾何ベースラインを超えている**ことを意味する。
- 注意: この検証窓は予測区間の先頭部分のみのため、コンペ全区間（中央値約4800点）の
  baseline ≈ 92ft とは直接比較できない（短い地平線では dip が小さく baseline も小さい）。

---

## 推論時の窓スライド

予測区間が L を超える場合、既知区間の末尾を prefix にした窓をスライドさせ、
各窓のアンカーには直前窓の予測値を carry する（窓境界でのみ誤差累積、毎ステップではない）。
typewell への cross-attention が全窓で絶対深さのアンカー情報を供給する。
