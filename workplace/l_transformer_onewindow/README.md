# l_transformer_onewindow — 一窓化（carry 廃止）

`k_offset_attention` との差分は **`L: 3072 → 10240` の 1 行のみ**
（dataset.py / model.py / diagnose.py / dump_carry.py は k_ のコピー・無変更）。

## 狙い

k_ の残ギャップの主犯は carry 累積 **+4.80ft**（val_tf 9.64 vs val_autoreg 14.44）。
予測区間長は p50=4840 / p99=9252 / max=10052 なので、L=10240 + 既知文脈 256 で
**99.7% の坑井が 1 窓・carry ゼロ**になり、この累積が構造的に消える。
残り 0.3%（2本程度）だけ従来どおり 2 窓 carry（`autoreg_fill` がそのまま処理）。

- 窓数/epoch は `n/(L/2)` により約 2/坑井へ自動減（全域はランダムアンカーでカバー）
- VRAM 実測: スモークで peak **0.83GB**（L=10240, batch 2, bf16）
- 学習時の Type-2 drift/jitter 拡張は残置（>L 坑井と頑健性のため。害はない）

## 実行

```bash
cd l_transformer_onewindow
uv run python train.py --limit 40 --epochs 1   # スモーク
uv run python train.py                          # フル学習
uv run python diagnose.py                       # 全154坑井 val_tf/val_autoreg 分離
```

## 判定

- 比較基準: k_ の best **12.11ft**（48坑井 autoreg・同一 val 分割・同一評価）
- 一窓化により val_autoreg ≈ val_tf（k_ で 9.64ft）に近づくのが理論上の期待。
  10ft 前後が出れば大成功、12.11 を下回れば採用。
- 採用時は k_ の `dump_carry.py`（コピー済み）→ `k_/ensemble_eval.py` に組み込み、
  アンサンブル・ブレンド構成を再探索 → `build_nb.py` 更新。
