# j_transformer_big — 大型モデル実験

`i_transformer_offset`（offset 特徴学習, 2.68M params, val_autoreg 15.65ft@48坑井）と
**データ・特徴・学習プロトコルを完全に同一**に保ったまま、モデルサイズだけを約10倍に
拡大した実験。容量が i_ の val_tf 10.55ft / carry 15.22ft の天井を押し上げるかを検証する。

## i_ からの変更点（モデル/学習のみ）

| 項目 | i_ | j_ (本実験) |
|---|---|---|
| d_model | 192 | **384** |
| enc / dec layers | 2 / 4 | **4 / 8** |
| ffn | 512 | **1536** |
| params | 2.68M | **26.04M** |
| batch × accum | 2 × 8 | **4 × 4**（実効 16 は維持） |
| lr | 6e-4 | **4e-4** |

- 窓・特徴（HORIZ_DIM=18, offset ch16/17 含む）・マスク戦略・val 分割（seed 42）は i_ と同一。
  `dataset.py` / `model.py` は i_ からのコピー（無変更）。
- VRAM 実測: peak **2.92GB**（RTX 3050 8GB, bf16 AMP, batch 4, L=3072）。
  エポックごとの peak は `history.json` の `vram_gb` に記録。

## 実行

```bash
cd j_transformer_big
uv run python train.py                        # フル学習（~7-8分/epoch）
uv run python train.py --limit 40 --epochs 1  # 動作確認・VRAM 計測
uv run python train.py --mode predict         # 提出 csv 生成
```

モデルサイズは CLI でも変更可: `--d-model --enc-layers --dec-layers --ffn --lr --batch-size --accum-steps`

## 判定基準

- 比較対象は i_ の **val_rmse（48坑井 autoreg carry）15.65ft**。同じ val 分割・同じ評価。
- 改善したら `f_transformer_driftnoise/diagnose.py` 相当で全 154 val 坑井の
  val_tf / val_autoreg を分離評価し、tier ブレンド（i_ + blend 13.78ft）とスタックして確認。
