# p_field_reflux — field をモデルへ還流して再学習（ROADMAP レバー2・本丸）

> **status: 検証済み・セグメント限定で採用 → val 新ベスト 11.40ft**（2026-07-07, 154坑井）
>
> - p_ 単体 14.22ft（k_ 14.44 から −0.2ft のみ。48坑井学習時評価は 12.67 で、
>   またも 154 坑井と乖離 = 原則④の再確認）
> - **単純な ens 置換/追加はすべて現ベスト 11.67 を上回れない**（11.70〜11.72）。
>   field を食べたモデルは OK ブレンドと誤差が相関し、多様性が落ちるため。
> - ただしセグメント別に見ると **外挿のみ点で 25.5 vs k_ 35.7 と大幅に強い**
>   （du0 減重付き field を外挿域でも活用できている）。
>   逆に候補ゼロ坑井では 23.6 vs 19.9 と弱い（field 依存で carry 力が低下）。
> - **採用構成（三分割 hybrid, val 11.40ft）**:
>   - strict カバー点: 0.7·OK_strict + 0.3·(p+k+ln+i+i43)/5
>   - 外挿のみ点: **p 単独**（oke ブレンド不要 = field は学習済みで内在化）
>   - 候補ゼロ点: (k+ln+i+i43)/4
> - 教訓: 還流の価値は「モデルを強くする」でなく「**field の使い方を文脈依存で
>   学習させる**」ことにあった。外挿域がその証拠。重み探索は blend_eval.py 参照。
> - **正式実装: `hybrid.py`**（純関数 `three_way_hybrid()` + val 検証 CLI）。
>   2026-07-08 検証: overall 11.40ft 再現、セグメント別 strict 9.69 /
>   外挿のみ 25.50 / 候補ゼロ 16.92ft。build_nb はこの関数を組み込むこと。

k_offset_attention のコピーに対し **ch16/17 を OK kriging field（o_gp）に置換**。
「手作りで潰さず生で見せる」原理の field 版。それ以外（モデル・窓・拡張・
val 分割 seed42・学習率・offset memory）は k_ と同一に固定し、効果を単離する。

## k_ からの差分

| ch | k_（旧） | p_（新） |
|---|---|---|
| 16 | 手作り K=3 平均転写 dip（アンカー相対） | **OK kriging 事後平均**（ext, du0=300, アンカー相対）。field 単独 strict 9.98ft ≫ 転写 15.8ft |
| 17 | 定数 `off_cov·exp(-dist/500)` | **点ごと `exp(-σ_OK/10)`**。σ_OK は較正済み（o_gp/validate_gp: 0-10ft帯 ratio 0.93-1.04） |

- field は `make_field_dump.py` で事前計算 → `field_dump.npz`、
  `attach_field(store, npz)` で埋める。
  **リーク回避: train 坑井は pool から自坑井を除外（leave-one-out）**。
  val は pool=train 619（本番 test と同じ構図）。候補ゼロ坑井は ch16/17 とも 0。
- offset memory（生系列 cross-attention）は従来どおり維持。

## 実行手順

```bash
cd p_field_reflux
uv run python make_field_dump.py       # ① field 事前計算（CPU, train/val）
uv run python train.py                 # ② 学習（GPU）
uv run python diagnose.py              # ③ 154 坑井診断
uv run python dump_carry.py            # ④ ens 素材 dump
uv run python make_field_dump_test.py  # ⑤ test 用 field 事前計算（提出パイプライン用）
```

field dump の仕様（npz キー・リーク方針・test 版の注意点・サニティ結果）は
**`FIELD_DUMP.md`** 参照。ローカルのサンプル test 3 坑井は train の複製なので、
精度検証には `--loo` が必須（既定は本番と同じ「自己除外なし」）。

## 提出パイプライン（build_nb.py → submission.ipynb, 2026-07-08）

新構成の提出 notebook はここが正本（旧 k_ 版 13.39ft を置換）:

```bash
uv run python build_nb.py                  # submission.ipynb + _localtest.py を生成
SUBMIT_LOCAL=1 uv run python _localtest.py # ローカル検証（サンプル test 3 坑井）
```

- 流れ: 生データ → 特徴量生成（e00 同一） → プール（全 773 train, offset と kriging で共用）
  → **OK field を in-notebook 計算**（variogram 埋め込み・`field_for_test` と同一ロジック）
  → 5 モデル carry（p は field_mode で ch16/17 = oke/σ、ln は cfg.L=10240 で自然に一窓）
  → **三分割 hybrid**（`hybrid.py` の関数をビルド時抽出）→ submission.csv
- ロジックはすべて正本ファイルからビルド時抽出（validate_kriging / gp_field /
  make_field_dump_test / hybrid）。二重管理なし。
- **Kaggle 手順**: 5 つの weights を `p_best_model.pt` / `k_best_model.pt` /
  `ln_best_model.pt`（= best_model_noaug.pt） / `i_best_model.pt` / `i_best_model_s43.pt`
  にリネームして Dataset にアップ → CONFIG セルの `DATA_ROOT`/`MODEL_DIR` を書換 → 実行。
  欠けた .pt はスキップされ残りで動く（p 欠落時の外挿のみ点は ens5 で代替）。
- ローカル検証（2026-07-08）: 3 坑井 dTVT RMSE **5.16ft**（旧構成 6.35ft）・欠損 0。
  kriging の exclude_wid によりローカルでは loo 挙動（セグメント点数が
  field_dump_test_loo.npz と完全一致 = 移植の正しさの確認）。本番 test では id
  不一致で no-op となり正しい「自己除外なし」構図になる。

## 比較基準・採用判断

- k_ 単体 carry: **14.44ft**（同一 val 154 坑井）
- 期待値（ROADMAP）: モデル単体 12 台なら OK レシピブレンド後 11 切りも
- ens/ブレンド評価は m_kriging/quick_hybrid.py 形式で
  （現ベスト: OK 置換レシピ 11.67 = o_gp/validate_gp）
