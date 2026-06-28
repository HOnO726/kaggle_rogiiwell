# Cross-Attention Transformer — 仕様書

TVT（True Vertical Thickness）予測のための Cross-Attention Transformer の設計・実装仕様。

---

## 概要

horizontal well の時系列データを **query**、typewell の地質参照ログを **memory** として、
cross-attention により typewell を参照しながら horizontal の各点で TVT を予測する。

```
horizontal [MD, X, Y, Z, GR, masked_TVT, mask_flag]   typewell [TVT, GR]
            (B, T_h, 7)                                 (B, T_tw, 2)
                  |                                           |
             horiz_proj                               typewell_proj
             PositionalEnc                            PositionalEnc
                  |                                           |
                  |                               TransformerEncoder
                  |                                  (self-attention)
                  |                                           |
                  +------------- cross-attention --------→ memory
                                       |
                                 TransformerDecoder
                                       |
                                  Linear(d_model→1)
                                       |
                                  TVT予測 (B, T_h)
```

---

## ファイル構成

| ファイル | クラス / 関数 | 役割 |
|---|---|---|
| `d01_transformer_cross_attention.py` | `WellCrossAttentionTransformer` | モデル定義 |
| `d01_transformer_cross_attention.py` | `PositionalEncoding` | 位置エンコーディング |
| `d02_transformer_dataload_cross.py` | `CrossWellDataset` | データセット |
| `d02_transformer_dataload_cross.py` | `crosswell_collate_fn` | バッチパディング |
| `d03_train_transformer_cross.py` | `main` / `run_epoch` | 学習ループ |

---

## d01 — モデル (`WellCrossAttentionTransformer`)

### クラス引数

| 引数 | デフォルト | 説明 |
|---|---|---|
| `horiz_input_dim` | — | horizontal 入力特徴次元（通常 7） |
| `typewell_input_dim` | `2` | typewell 入力特徴次元（TVT, GR） |
| `d_model` | `128` | 内部表現次元 |
| `nhead` | `8` | attention ヘッド数 |
| `num_encoder_layers` | `2` | typewell エンコーダの層数 |
| `num_decoder_layers` | `4` | horizontal デコーダの層数 |
| `dim_feedforward` | `256` | FFN 中間層次元 |

### forward シグネチャ

```python
def forward(
    horiz_x,                     # (B, T_h, horiz_input_dim)
    typewell_x,                  # (B, T_tw, typewell_input_dim)
    typewell_key_padding_mask,   # (B, T_tw) — padding 位置は True
) -> Tensor  # (B, T_h) — 各時刻の TVT 予測値
```

### 処理フロー

1. `typewell_proj`: typewell を `d_model` 次元に投影
2. `pos_encoder`: 位置エンコーディングを加算（`max_len=20000`）
3. `typewell_encoder`: TransformerEncoder（self-attention）で typewell を符号化 → `memory`
4. `horiz_proj`: horizontal を `d_model` 次元に投影
5. `pos_encoder`: 同じ位置エンコーダを共有
6. `decoder`: TransformerDecoder — horizontal を query、`memory` を key/value として cross-attention
7. `output`: Linear で各時刻の TVT スカラーに変換

### PositionalEncoding

```
pe[pos, 2i]   = sin(pos / 10000^(2i/d_model))
pe[pos, 2i+1] = cos(pos / 10000^(2i/d_model))
```

`max_len=20000` の事前計算テーブル。forward 時に `pe[:, :T]` を切り出して加算。

---

## d02 — データセット (`CrossWellDataset`)

### クラス定数

| 定数 | 値 | 説明 |
|---|---|---|
| `HORIZ_INPUT_DIM` | `7` | horizontal 特徴次元（変更禁止） |
| `TYPEWELL_INPUT_DIM` | `2` | typewell 特徴次元（変更禁止） |
| `MAX_HORIZ_LEN` | `1024` | horizontal のシーケンス上限（→ Kaggle 推奨 `2048`） |
| `MAX_TYPEWELL_LEN` | `512` | typewell のシーケンス上限（→ Kaggle 推奨 `1024`） |

### 入力特徴の構成

**horizontal（7次元）:**

| 次元 | 特徴 | 備考 |
|---|---|---|
| 0 | MD | Measured Depth |
| 1 | X | 座標 |
| 2 | Y | 座標 |
| 3 | Z | 座標 |
| 4 | GR | ガンマ線ログ |
| 5 | masked_TVT | mask_start 以前は実測値、以降は 0 |
| 6 | mask_flag | 既知=0、予測対象=1 |

**typewell（2次元）:** TVT, GR

### マスキング戦略

```
mask_start ∈ [T×0.1, T×0.6)  ← ランダムサンプリング

index:  0 ... mask_start-1 | mask_start ... T-1
TVT:    実測値              | 0（マスク）
flag:   0（既知）           | 1（予測対象）
```

訓練ごとにマスク位置をランダムに変えることで、任意の地点以降を予測する汎化能力を学習する。

### シーケンス切り出し

データ全長は median 6576 行（horizontal）/ 1874 行（typewell）。  
`MAX_HORIZ_LEN` / `MAX_TYPEWELL_LEN` を超える場合はランダムウィンドウで切り出す。

```python
win_start = randint(0, T - MAX_LEN)
sequence  = sequence[win_start : win_start + MAX_LEN]
```

### `crosswell_collate_fn`

バッチ内で最長シーケンスに合わせてパディング。

| テンソル | shape | パディング値 |
|---|---|---|
| `horiz_X` | `(B, T_h_max, 7)` | 0 |
| `typewell_X` | `(B, T_tw_max, 2)` | 0 |
| `tw_pad_mask` | `(B, T_tw_max)` | `True`（padding 位置） |
| `mask_flag` | `(B, T_h_max)` | `-1`（padding 位置） |
| `data_y` | `(B, T_h_max)` | 0 |

`tw_pad_mask` は `TransformerEncoder` / `TransformerDecoder` の `key_padding_mask` にそのまま渡せる。

---

## d03 — 学習ループ

### ハイパーパラメータ

| 変数 | 現在値 | Kaggle 推奨 | 説明 |
|---|---|---|---|
| `BATCH_SIZE` | `4` | `8` | バッチサイズ |
| `EPOCHS` | `1` | `30` | エポック数 |
| `LR` | `1e-3` | `1e-3` | Adam 初期学習率 |
| `VAL_RATIO` | `0.2` | `0.2` | 検証割合 |
| `GRAD_CLIP` | `1.0` | `1.0` | 勾配クリッピング上限 |

### 損失関数 (`masked_mse`)

`mask_flag == 1` の位置のみで MSE を計算する。  
既知部分（0）とパディング（-1）は損失に含めない。

```python
valid = mask_flag == 1
loss  = MSE(pred[valid], target[valid])
```

### 学習率スケジューラ

`CosineAnnealingLR(T_max=EPOCHS)` — エポックごとに余弦曲線で減衰。

### モデル保存

検証 loss が改善したエポックのみ `SAVE_PATH` に `state_dict` を保存する（`*` マーク付きで表示）。

---

## 実行方法

```bash
cd transformer_code
uv run python d03_train_transformer_cross.py
```

---

## VRAM ガイドライン

| 環境 | `MAX_HORIZ_LEN` | `MAX_TYPEWELL_LEN` | `BATCH_SIZE` | `d_model` | 推定 VRAM |
|---|---|---|---|---|---|
| ローカル CPU 確認 | 1024 | 512 | 4 | 128 | ~0.5 GB |
| Kaggle T4/P100 推奨 | 2048 | 1024 | 8 | 256 | ~4 GB |
| Kaggle 上限目安 | 4096 | 1024 | 4 | 256 | ~8 GB |

`MAX_HORIZ_LEN=2048` で全データの median（6576 行）の約 31% をカバー。  
全長を使いたい場合は Flash Attention への置き換えが必要。
