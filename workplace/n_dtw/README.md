# n_dtw — 制約付き DTW 絶対アンカー（ROADMAP レバー6 / MODEL_OPTIONS ハイブリッド3）

> **status: 検証済み・不成立**（2026-07-07, val 154 坑井）。
> RMSE は field prior と同値（ブレンド最良 34.79 vs prior 34.80）。
> p50 は 6.14→5.65ft と改善するが p90 は不変〜微悪化で、RMSE には寄与しない。
> 拘束なし pure DTW は 108ft と崩壊（typewell 絶対マッチの過去の失敗を再確認）。
> uncovered（候補ゼロ系）坑井の救済にもならない（98.4→98.8ft）。
> **typewell/GR 系はこれで 6 連敗** — GR 実効相関 r=0.77 の床と整合。
> 唯一の残り火: p50 改善分を LGBM 学習型ブレンダー（レバー1）の入力
> `dtw_dump.npz` として渡す価値は僅かにある。詳細は下表。

```
          scheme | α= 1.0 | α= 0.5 | α=0.25 |  cov  | uncov | p50/p90(α=1) | wells +/-
--------------------------------------------------------------------------------------
     field prior |  34.80 |    -   |    -   | 13.43 |  98.39 |  6.14/39.40 |    -
        pure B60 | 108.11 |  61.98 |  43.29 | 108.76| 102.53 | 66.11/186.6 |   9/145
           band8 |  35.40 |  35.03 |  34.90 | 13.46 | 100.28 |  5.67/38.37 |  67/ 84
   band10 soft.5 |  34.93 |  34.81 |  34.79 | 13.45 |  98.76 |  5.65/39.37 |  69/ 80
   band15 soft.5 |  35.09 |  34.83 |  34.79 | 13.78 |  98.92 |  5.72/39.30 |  64/ 87
```
（full RMSE は非カバー点 anchor 一定 fallback 込み。covered 内比較が本質）

横坑 GR ↔ typewell GR の系列照合で坑井中間に絶対 TVT アンカーを打つ古典手法の検証。
GPU 不要・学習不要の安価検証（採用条件「まず誤差分布を測る」に対応）。

## 定式化

TVT は坑井に沿って非単調なので素朴な単調 DTW は不可。代わりに
**dip_resid（= TVT − baseline_TVT, 滑らか）を状態とした Viterbi DP** で解く:

- 状態: dip グリッド（0.5ft 刻み）、時間: 予測区間の horizontal 点（stride 2）
- 放出コスト: `gr_rel(t) · (gr_h_smooth(t) − gr_tw_smooth(baseline(t)+dip))² / σ²`
  - σ は坑井ごとに既知区間 [0, PS) で較正（照合が効かない坑井は自動で prior 寄りに）
  - typewell TVT 範囲外の状態は中立コスト 1.0、コストは 3σ でクリップ
- 遷移コスト: `λ_t · (Δdip)²`（λ_t は既知区間の dip 荒さに整合、1 ステップ ±1.5ft まで）
- 拘束: field 事前分布（m_kriging wmean LV=200/LU=300）まわりの
  ハードバンド ±B ＋ 二次ソフトペナルティ λ_p
- PS アンカーで状態固定スタート（絶対アンカー）。経路の連続性が系列照合を担う。

過去の失敗（typewell 点ごと絶対マッチ → 系統バイアスで anchor_constraint 大幅悪化）
との違いは、MODEL_OPTIONS の指示どおり **field/offset 由来の事前分布で探索を拘束**する点。

## ファイル

| ファイル | 役割 |
|---|---|
| `validate_dtw.py` | val 154 坑井での検証。スキーム（バンド幅 B / λ_p / 遷移剛性）× ブレンド α の RMSE 表を出力 |
| `dtw_dump.npz` | `--dump` 時に band25 スキームの DTW 予測（wid → 予測区間 dip）を保存。LGBM ブレンダーの入力候補 |

実行: `cd n_dtw && uv run python validate_dtw.py [--limit N] [--dump]`

依存: `k_offset_attention/dataset.py`（loader）, `m_kriging/validate_kriging.py`（field prior）
