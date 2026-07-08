# o_gp — ordinary kriging 本式化＋GP 主体ブレンド（ROADMAP レバー4→1）

> **status: 検証済み・レバー4 は採用、レバー1 は不成立**（2026-07-07, val 154 坑井）
>
> - **OK kriging 置換で 11.86 → 11.67 の新ベスト**（field 単独 strict 10.62 → 9.98）。
>   バリオグラム: s²(u_rel) はアンカー距離にほぼ線形成長、lv はデータ窓超（≒線形バリオグラム）、
>   nugget 極小。冗長減重が効いた（−0.64ft）。外挿のみ点は改善なし（37.5≈38.0）。
> - **σ_OK は 0–10ft 帯でほぼ完全キャリブレーション**（ratio 0.93–1.04）、大 σ では過大（保守的）。
> - 定数 σ_m の分散ブレンドは固定レシピに勝てず（11.96 @σ_m=14）。
> - **LGBM ブレンダー（レバー1）は OOF 11.66 で base 11.67 と同値 = 不成立**。
>   well 単位 GroupKFold で fold 間が激しく不均質（best_iter=1 が 3/5 fold）。
>   残差はこれらの特徴では学習不能。外挿のみ点だけ 29.1→27.8 と僅かに拾う。
> - strict 重みの再チューニング: w=0.8 で 11.66（微差）。
>
> **次**: field 還流（レバー2）に oks/oke/σ_OK チャネル（gp_dump.npz）をそのまま使える。

「GP を主とし transformer を添える」構成の実装。m_kriging の簡易版
（手調整 LV=200 の指数重み平均＋二段固定重み 0.7/0.3）を、
データ推定の共分散構造と事後分散ベースの原理的ブレンドに置き換える。

## パイプライン

1. **variogram.py** — train pool 619 坑井からアンカー相対 dip 場の
   異方性バリオグラム γ(Δv, u_rel) を推定 → `variogram.json`
   - 分離型モデル: γ = s²(u_rel) · [n0 + (1−n0)(1 − exp(−Δv/lv))]
   - 所見: s² はアンカー距離にほぼ線形成長（ランダムウォーク的）、
     Δv 方向はレンジがデータ窓（3000ft）を超える ≒ 線形バリオグラム領域
2. **gp_field.py** — 点ごと ordinary kriging（バッチ solve）。
   事後平均＋分散を返す。冗長サンプルは共分散で自動減重。
   外挿サンプル（u 範囲外クランプ）は du に応じた nugget 膨張で減重
3. **validate_gp.py** — val 154 坑井で検証:
   - field 単独（strict / 外挿のみ）: wmean vs OK
   - end-to-end: 現行レシピ再現 / OK 置換 / 分散ブレンド w=σ_m²/(σ_m²+σ²_OK)
   - σ_OK キャリブレーション表（LGBM ブレンダー入力の妥当性確認）
   - → `gp_dump.npz`（OK 平均・分散。ブレンダー/提出パイプライン用）

依存: `k_offset_attention/dataset.py`, `m_kriging/validate_kriging.py`,
モデル ens は k+ln+i+i43 の carry_dump（現ベスト 11.86 構成）。

実行: `cd o_gp && uv run python variogram.py && uv run python validate_gp.py`
