# k_offset_attention — 実装

設計は `IDEA.md` を参照（案 A: memory 連結 + source-type embedding を採用）。

## ステータス

- **実装済み・未実行**（j_transformer_big のフル学習が GPU を使用中のため、
  実行はその完了後。py_compile による構文チェックのみ済み）。
- 実行したら最初に `--limit 40 --epochs 1` でスモーク（動作・VRAM・offset カバレッジ確認）。

## ファイル構成（i_transformer_offset からの差分）

| ファイル | 差分 |
|---|---|
| `dataset.py` | `compute_offset_features` が offset 生系列を `w.off_srcs` に保存。新関数 `build_offset_memory(w,s,e,a)` が窓ごとに (T_off≤1536, 7ch) トークン列を生成。collate に `offmem`/`offmem_pad` 追加。ch0-17・窓・正規化は i_ と同一 |
| `model.py` | 新クラス `WellOffsetTransformer`。typewell memory（encoder+PE, 従来どおり）と offset memory（MLP 射影のみ・**PE 無し**）を連結し source-type embedding で区別。offset 空でも typewell が memory に残るので NaN 安全 |
| `train.py` | offset memory の受け渡しと VRAM 記録を追加した以外、Config 含め i_ と完全同一（d_model 192, 実効バッチ 16, lr 6e-4, seed 42） |

## 実行（j_ 完了後）

```bash
cd k_offset_attention
uv run python train.py --limit 40 --epochs 1   # スモーク（VRAM 実測）
uv run python train.py                          # フル学習
uv run python train.py --mode predict           # 提出 csv
```

## 判定（IDEA.md §6）

- 比較基準: i_ の best val_rmse **15.65ft**（48坑井 autoreg carry・同一 val 分割・同一評価）
- **val_autoreg < 14ft で採用** → f_ の diagnose 相当で全 154 坑井評価 → tier ブレンドとスタック
- 必須チェック: offset 無し坑井（~19%）の成績が i_ と同等か（劣化したら padding 処理のバグを疑う）
