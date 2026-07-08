# ROGII Wellbore Geology — 実験・作業まとめ

水平坑井の PS 点以降の **TVT（地質深さ）** を予測する Kaggle コンペ。評価は予測点の
`dTVT = manualTVT - predictedTVT` の RMSE（小さいほど良い）。本ファイルは 2026-06-30〜07-04 の
モデル改善実験の記録。

- **最終成果**: LB **12.555**（大幅改善）。最良構成 = offset 特徴学習モデル ×2 アンサンブル + 距離ティア offset ブレンド。
- **最大の発見**: 近傍 offset well（空間的に近接・平行な既知坑井）の dip 転写が唯一効いた新情報。
  typewell/GR ベースの手当ては 5 連敗。

---

## 1. モデルの基本設計（既存）

- **Cross-Attention Transformer**: horizontal を query、typewell を memory とし、各点の
  **dip 残差** `dip_resid(t) = TVT(t) - baseline_TVT(t)` を回帰。`baseline_TVT` は幾何（Z）から引く。
- **窓＋再アンカー**: 窓内の最後の既知点をアンカー a とし、ターゲットは `dip(t) - dip(a)`（アンカー相対）。
- **推論（carry）**: 窓をスライドし、各窓のアンカー dip を直前窓の予測で引き継ぐ自己回帰。
- 入力 horizontal 16次元 `[MD,X,Y,Z,GR,masked_TVT,...]`、typewell 4次元 `[GR, dGR/dTVT, GR_smooth, TVT_rel]`。

---

## 2. 診断（`f_transformer_driftnoise/diagnose.py`, `visualize_worst.py`）

評価は全 154 val 坑井で 2 指標に分離（`diagnose.py`）:

| 指標 | 意味 | f_ の値 |
|---|---|---|
| baseline（アンカー dip 一定） | 何も予測しない | 106.5 ft |
| **val_tf**（teacher forcing・1窓） | 純粋な汎化性能 | **11.3 ft** |
| **val_autoreg**（carry・本番形） | 提出時に出る値 | **17.7 ft** |

**ギャップの分解**:
- 汎化ギャップ = val_tf − train ≈ **+2.3ft**（小さい＝過学習ではない）
- carry 累積（exposure bias）= val_autoreg − val_tf ≈ **+6.5ft**（頭打ちの本体）

**最悪坑井の可視化**（`worst_viz/`）で判明した失敗パターン（統一根本原因）:
> モデルは滑らかな単調トレンドを引くだけで、真の dip の構造を追えていない。
> 急傾斜 → 傾き過小予測 / 平坦 → 存在しない傾きを幻視 / 反転 → 見逃す。carry がそのバイアスを増幅。
- 差別化要因は dip の急峻さ・非単調性（GR 欠損率は最悪≈中央値 31% で犯人でない）。
- RMSE は点数加重・二乗なので、長く急傾斜な数本が集計を支配（708caea9 単独で全 SE の約16%）。

---

## 3. 効かなかった手当て（typewell/GR 系 5 連敗）

いずれも「再学習前に安価な検証で前提を確認」→ 多くは検証段階で否定、実装したものも改善せず。

| # | 施策 | ディレクトリ/スクリプト | 結果(val_autoreg) | 判定 |
|---|---|---|---|---|
| 1 | 相関特徴（平滑 nn-vote dip + 信頼度） | `g_transformer_corr/` | 17.72 → 18.44 | ✗ 横ばい〜悪化 |
| 2 | carry 安定化（窓オーバーラップ・ブレンド推論） | `f_.../carry_stabilize.py` | 17.72（改善なし, 増やすと悪化） | ✗ |
| 3 | 損失の傾き重み付け（急傾斜を boost） | `h_transformer_lossweight/` | 17.72 → 18.90 | ✗ 悪化 |
| 4 | GR 平滑化（typewell/horizontal 両方） | `f_.../validate_gr_smooth.py` | 検証で否定（マッチ悪化） | ✗ |
| 5 | typewell 絶対 TVT へのソフトアンカー拘束 | `f_.../anchor_constraint.py` | 17.72 → 34〜71（大幅悪化） | ✗ |

**学んだこと**:
- モデルは crude な相関特徴（手作り nn dip: アンカー相対 RMSE 114ft）より **6倍良い**。「相関を無視」は誤り。
- GR 平滑化は逆効果（マッチの識別力は細かい変動由来）。急傾斜坑井は生 GR で既に r≈0.9（形は読めている）。
- **相関 r が高くても絶対レベルは保証されない**（typewell 絶対マッチは系統バイアス → アンカー拘束は悪化）。
- 傾きを当てられないのは重み不足でなく **その地点の情報限界**（GR↔typewell 相関が弱い）。
- carry 累積の一部は「遠方が単に難しい」分でもあり、推論平滑化では消せない。

→ **単一坑井ペア（horizontal + その typewell）の枠内では ~17.7ft が実質的な天井**。

---

## 4. ブレークスルー: 近傍 offset well（`offset-well-breakthrough`）

### 4.1 空間分布チェック（`f_.../spatial_check.py`）
- 座標は**グローバル系**（X 幅 17.8万 ft、散らばり/坑井長 = 9.6）。
- 773 坑井は**密に平行配置**: 最近傍距離 中央値 **467ft**（坑井長 6084ft の 0.08倍）、
  最近傍ペアの**方位差 中央値 0.5°・91% が 30°以内**。
- 注: 添付の test 3 坑井は train を test 形式にしたサンプル（実 test は非公開）。評価は val split で行う。

### 4.2 offset well の予測力検証（`f_.../validate_offset_well.py`）
各対象坑井に近接・平行な train 坑井（dip 全区間既知）の `dip_resid` を、
along-lateral 座標 `u = X·cos(az)+Y·sin(az)` で線形補間して転写:

| 手法 | pt-weighted | median坑井 |
|---|---|---|
| **offset 転写（anchor 相対）** | **15.81** | **7.70** |
| model carry | 17.72 | 11.48 |
| model tf | 11.30 | — |

- **offset 単独で carry を上回る**。カバレッジ 125/154 = 81%。
- 距離別: **<300ft → RMSE 8.1**（tf 天井すら下回る）, 300-600 → 13.6, 600-1000 → 11.3, 1000-1500 → 25.3。
- **なぜ効くか**: carry のようにドリフトせず（既知地質の空間転写）、typewell 絶対マッチのように
  バイアスもしない（同地質を実際に貫いた隣接坑井）。対象 XY は test でも全区間既知 → test で計算可能。

### 4.3 推論ブレンド（`f_.../blend_offset.py`）
`blended = (1-w)·carry + w·offset_anchored`、w は offset 距離のティア:

| 構成 | pt-weighted |
|---|---|
| model_only（f_） | 17.72 |
| **f_ + tier ブレンド** | **14.23**（−3.49） |

全実験で**初の実質改善**。再学習ゼロ。

### 4.4 offset 特徴の学習（`i_transformer_offset/`）
offset 転写 dip を入力特徴に追加して学習:
- **ch16 = offset 転写 dip（アンカー相対）**、**ch17 = offset 信頼度** `off_cov·exp(-dist/500)`。HORIZ_DIM 16→18。
- リーク回避: train ターゲットのプール=train（自己除外）/ val ターゲット=train のみ / test=train 773 全部。

| 構成 | val_tf | val_autoreg | carry累積 |
|---|---|---|---|
| f_ | 11.26 | 17.72 | +6.46 |
| **i_（offset 特徴）** | **10.55** | **15.22** | **+4.67** |

carry 累積も減少（ドリフトフリー信号が累積を抑制）。

### 4.5 学習 + ブレンドのスタック（相補的）
| 構成 | pt-weighted |
|---|---|
| f_ | 17.72 |
| f_ + blend | 14.23 |
| i_ | 15.22 |
| **i_ + blend** | **13.78**（元比 −3.94, −22%） |

---

## 5. 計算資源の活用検証（アンサンブル / TTA / 重み最適化）

notebook の 90分予算に対し推論は 2分。seed 違い 4 モデルを追加学習（`train.py --model-seed/--tag`,
分割は seed42 固定）し全 val で評価（`ensemble_eval.py`, `blend_tune.py`）:

| 構成 | pt-weighted |
|---|---|
| 単体 i_ + blend | 13.78 |
| **アンサンブル×2 + blend** | **13.57**（−0.21） |
| ＋ ブレンド重み最適化 `tier(1/.7/.4/.15)` | **13.54**（−0.03） |
| アンサンブル×3 / ×4 + blend | 13.75 / 13.82（悪化） |
| ＋ TTA（known_len 複数平均） | 効果ゼロ |

**結論**: 追加計算はほぼ精度に変換されない。理由 (1) モデル誤差が相関（同一アーキ・特徴・offset 支配）→
アンサンブルの旨味が薄く弱 seed は害、(2) offset ブレンドが既に主役かつ最適近く。
90分が余るのは「信号を取り切っている」ため。

---

## 6. 最終構成と提出

- **最良構成（val 13.54ft）** = i_ の **アンサンブル×2（best_model.pt + best_model_s43.pt）** +
  距離ティア offset ブレンド `w = 1.0/0.7/0.4/0.15 (d<300/600/1000/else)`。
- **提出 notebook**: `i_transformer_offset/submission.ipynb`（`build_nb.py` で生成）。
  生データしか無い Kaggle 環境で自己完結: 特徴生成(e00 同一) → offset プール(全 train) →
  ×2 モデル carry 平均 → tier ブレンド → submission.csv。
- **Kaggle 手順**: `best_model.pt` と `best_model_s43.pt` を Dataset にアップ → CONFIG セルの
  `DATA_ROOT`/`MODEL_DIR` を書換 → 実行。stats は .pt 内包。
- ローカル検証（`SUBMIT_LOCAL=1 uv run python _localtest.py`）でサンプル 3 坑井 dTVT RMSE 6.0ft、欠損 0。

---

## 7. ディレクトリ / 主要スクリプト

| パス | 役割 |
|---|---|
| `f_transformer_driftnoise/` | ベースライン（drift/jitter 拡張）。診断・検証スクリプト群の置き場 |
| `f_.../diagnose.py` | val_tf / val_autoreg の分離評価 |
| `f_.../visualize_worst.py`, `worst_viz/` | 最悪坑井の予測 vs 正解の可視化 |
| `f_.../carry_stabilize.py` | 窓オーバーラップ推論（✗） |
| `f_.../validate_gr_smooth.py` | GR 平滑化の検証（✗） |
| `f_.../anchor_constraint.py` | typewell 絶対アンカー拘束（✗） |
| `f_.../spatial_check.py` | 空間分布チェック（グローバル座標・平行配置を確認） |
| `f_.../validate_offset_well.py` | offset well 予測力の検証（○） |
| `f_.../blend_offset.py` | offset 推論ブレンドの検証（○） |
| `g_transformer_corr/` | 相関特徴の実験（✗ 横ばい） |
| `h_transformer_lossweight/` | 損失重み付けの実験（✗ 悪化） |
| **`i_transformer_offset/`** | **offset 特徴学習（本命）。最終モデル・提出 notebook** |
| `i_.../train.py` | 学習（`--model-seed`/`--tag` でアンサンブル素材生成） |
| `i_.../ensemble_eval.py`, `blend_tune.py` | アンサンブル/TTA/ブレンド重みの評価 |
| `i_.../build_nb.py` → `submission.ipynb` | 提出 notebook のビルダーと本体 |
| `i_.../best_model{,_s43,_s44,_s45}.pt` | 学習済みモデル（アンサンブルは s42+s43 を使用） |

---

## 8. モデル大型化（`j_transformer_big/`, 2026-07-04）— ✗ 容量は天井でない

i_ と同一プロトコル（データ・特徴・窓・val 分割）でモデルのみ 2.68M → **26.04M**
（d_model 384 / enc 4 / dec 8 / ffn 1536, lr 4e-4, 実効バッチ 16 維持）:

| 構成 | best val_rmse (48坑井 autoreg) |
|---|---|
| i_ (2.68M) | **15.65** @ep24 |
| j_ (26.04M) | 16.70 @ep7（ep17 で early stop） |

- train_rmse は同等以下まで下がるが val_autoreg は改善せず → **容量不足が頭打ちの原因ではない**
  （driftnoise 診断「汎化ギャップ +2.3ft は小さい・主犯は carry 累積」の追認）。
- 注意点: best が ep7 と早く、cosine 減衰の途中（lr 2.85e-4）で patience=10 に達した。
  低 lr 帯まで回せば多少縮む余地はあるが、i_ 超えの見込みは薄く再試行はしない。
- VRAM peak 2.92GB（8GB 中）。大型化自体は資源的には可能で、j_ の学習済み重みは
  `j_transformer_big/best_model.pt` に保存済み（アンサンブル素材としての価値は要検討）。

## 9. offset attention（`k_offset_attention/`, 2026-07-04）— ○ 単体で大幅改善

offset well を手作り転写特徴（ch16/17）でなく **memory トークン列として cross-attention で
直接参照**させる（設計は `k_offset_attention/IDEA.md`、案 A = memory 連結 + source-type
embedding）。モデルサイズ・プロトコルは i_ と完全同一（2.72M params）。

| 指標（154 val 坑井, pt-weighted） | i_ | **k_** |
|---|---|---|
| val_tf | 10.55 | **9.64** |
| val_autoreg | 15.22 | **14.44** |
| carry 累積 | +4.67 | +4.80 |
| 48坑井 best（学習時指標） | 15.65 @ep24 | **12.11 @ep30** |

- **出力側 tier ブレンドはもう効かない**（14.44 → 全スキーム微悪化）。学習が offset 信号を
  取り込み切った証拠で、「手作り特徴はモデルに負ける」パターンの再確認。
- offset 有無別: あり 125 坑井 = **12.26ft** / 無し 29 坑井 = 21.23ft（悪化ではなく元々難しい群。
  ワースト10 の 7 本が offset 無し）。改善は offset あり坑井に集中。
- VRAM peak 0.37GB と軽量（memory 連結 2560 トークンでも問題なし）。

### 9.1 異アーキ・アンサンブル（`k_.../dump_carry.py`, `ensemble_eval.py`）

carry 予測を npz にダンプして組合せ評価（GPU 不要）:

| 構成 | +0 | +tier×0.5 | +tier×1.0 |
|---|---|---|---|
| i_ens2（現行提出のベース） | 14.72 | 13.75 | **13.54** |
| k_ 単体 | 14.44 | 14.33 | 14.66 |
| k+i (50/50) | 13.92 | 13.50 | 13.63 |
| **k+i+i43 (1:1:1)** | 13.89 | **13.39** | 13.49 |

- **新ベスト 13.39ft**（現行 13.54 から −0.15）。異アーキ混合 > 同アーキ seed 混合。
- k_ が入る構成では最適 tier 重みが ×0.5 に半減（k_ が offset を吸収済みのため）。
- k_ の seed43 も学習したが弱く（単体 15.72、48坑井 best 13.14）、**足すと悪化**
  （k2+i2 = 13.63 > 13.39）。「弱 seed は害」の再現。k_s43 は不採用。

### 9.2 新・提出構成（`k_.../build_nb.py` → `submission.ipynb`）

- **最終構成（val 13.39ft）** = `k_/best_model.pt` + `i_/best_model.pt` + `i_/best_model_s43.pt`
  の等重み平均 + 距離ティア offset ブレンド **×0.5**（`w_tier_tuned × 0.5`）。
- notebook はアーキを state dict から自動判別（`offset_proj` の有無）。k_ には offset memory
  を窓ごとに構築して与える。欠けた .pt はスキップして残りで動く。
- Kaggle へは 3 ファイルを `k_best_model.pt` / `i_best_model.pt` / `i_best_model_s43.pt` に
  リネームして Dataset にアップ。
- ローカル検証（`SUBMIT_LOCAL=1 uv run python _localtest.py`）: サンプル 3 坑井
  dTVT RMSE 6.35ft・欠損 0（旧構成 6.0ft と同水準, n=3 は誤差範囲）。

## 10. dip 場の空間回帰＝クリギング簡易版（`m_kriging/`, 2026-07-04）— ◎ 最大の伸び

「dip_resid は 773 本の平行坑井が密サンプリングする 2D 場 dip(u,v)」という見方の検証。
GPU・学習不要（`validate_kriging.py`）。全近傍 train 坑井（重心 3000ft・方位 30° 以内）を
対象 frame に投影し、点ごとに側方距離の指数重み平均（wmean, LV=200ft）。
アンカー u での自値正規化＋アンカー整列は offset 転写と同じ。

| 手法（154 val 坑井, アンカー相対） | covered RMSE | カバレッジ |
|---|---|---|
| offset 転写 K=3 線形（従来） | 15.81 | 81%（坑井） |
| **field wmean LV=200** | **10.56** | 86.4%（点） |
| （参考）k_ モデル carry / tf 天井 | 14.44 / 9.64 | 100% |

- 距離ティア別: <300ft → 8.3 / <600 → 11.8 / <1000 → 10.1 / **≥1000 → 9.8**（遠くても崩れない）。
- 側方 dip 勾配の 1 次回帰（wlin）は**悪化**（遠方外挿が暴れる）。0 次の重み平均が正解。
- LV は 200〜800 でほぼ不感（200 が僅差ベスト）。

### 10.1 モデルとの点ごとブレンド（`m_kriging/blend_field_model.py`）

covered 点のみ `(1-w)·model + w·field`、非カバー点（13.6%）は model:

| model base | w=0 | w=0.5 | **w=0.7** | w=1.0 |
|---|---|---|---|---|
| k_ 単体 | 14.44 | 13.07 | 12.94 | 13.22 |
| **k+i+i43 ens** | 13.89 | 12.22 | **12.04** | 12.36 |

- **12.04ft**（現行提出 13.39 から −1.35, −10%）。tier ブレンドは field に完全上位互換
  され不要（field w=1.0 単独でも 12.36 < 13.39）。

### 10.2 カバレッジ拡張と可変ブレンドの検証（2026-07-05, v2）

非カバー 13.6% の内訳判明: **大半は候補坑井ゼロの 17 坑井まるごと（点数の 11%）**で、
u 範囲外の端部は +2.7% のみ。3 案を検証:

| 案 | 結果 |
|---|---|
| 端部外挿を同じ w で混ぜる | ✗ 12.47（外挿点の質 16-26ft が汚染） |
| 信頼度可変 w(t)=wmax·sw/(sw+s0) | ✗ 12.50（厳密カバー内では場の質が一様で無益） |
| **二段: 厳密=0.7 / 外挿のみ点=0.3**（`quick_hybrid.py`） | **○ 11.91（新ベスト）** |

- 学び: 厳密カバー内の field は sw によらず一様に良い（信頼度重みが効かない理由）。
  外挿点は質が落ちるので**別の小さい固定重み**が正解。
- 候補ゼロの 17 坑井（11%）は field では埋まらない → モデル/別系統の担当（残レバー）。

## 11. 一窓化 = carry 廃止（`l_transformer_onewindow/`, 2026-07-05）— ○ 構造目標達成・伸びは小

k_ との差分は **L: 3072 → 10240 の1行のみ**（既知 256 + 予測 p99=9252 が1窓に収まり、
99.7% の坑井で carry ゼロ）。VRAM 0.93GB・40 epoch 完走（best @ep35）。

| 指標（154 val 坑井） | k_ | **l_** |
|---|---|---|
| val_autoreg | 14.44 | **14.16** |
| carry 累積（autoreg − tf） | +4.80 | **−0.06（ゼロ達成）** |
| offset 無し 29 坑井 | 21.23 | 20.59 |
| 48坑井 best（学習時指標） | 12.11 | 12.89 |

- **carry 累積は設計どおり完全に消えた**。しかし単体改善は 0.3ft 弱 — k_ の「+4.8ft」の
  大部分は探索済みの仮説どおり「遠方が単純に難しい」分であり、累積そのものは小さかった。
  1 窓でアンカーから 5000-10000 点先を当てる難しさと相殺した形。
- **field ブレンド後はほぼ同着**: k+l+i+i43+field(w=0.7) = 12.06 vs k+i+i43+field = **12.04**。
  field が covered 点のドリフトフリー情報を既に供給しており、l_ の利点と重複するため。
- 収束は k_ より遅い（窓数/epoch 半減 + 長距離予測の難化）。best は最終盤 ep35。
- 位置づけ: 単体では採用せず。**Mamba/S4 等の長系列アーキ路線の完全消去**と、
  「carry はもう問題でない」ことの確定が成果。今後の再学習（field 還流等）は
  k_ ベース（L=3072）で行う方が学習効率・精度とも有利。

## 12. drift/jitter ノイズ拡張の ablation（`l_.../train_noaug.log` 等, 2026-07-05）

「学習時に注入する drift σ=6ft / jitter σ=2ft が精度を阻害していないか」（一窓化 l_ では
推論時文脈が常に真値なので不整合、というユーザー指摘）を l_ で σ=0 にして検証:

| 指標（154 val 坑井） | l_（σ=6/2） | l_noaug（σ=0） |
|---|---|---|
| val_autoreg | **14.16** | 14.71 |
| per-well p50 | 9.5 | **8.7** |
| per-well p90 | **17.9** | 20.4 |
| 48坑井 best（学習時指標） | 12.89 | 12.21 |

- **仮説は半分正しかった**: ノイズ除去で典型坑井は改善（ヘッジ害は実在）するが、
  難坑井の裾が悪化（ノイズは裾の正則化として機能）。RMSE は裾支配なので合計は負け。
- 48坑井サブセットは難坑井が少なく**逆の結論を出す**（12.21<12.89）。全量評価必須の教訓。
- 中間量 σ=3/1（`--tag _mid`）を学習中 — p50 と p90 の両取りが狙い。

### 12.1 ノイズあり/なしアンサンブルの検証（2026-07-05）

| 構成 | model-only | +二段field(0.7/0.3) |
|---|---|---|
| l+ln（ペア単独） | 14.19（裾は回復せず） | — |
| l+ln+k | **13.75（model単体系の最良）** | 12.30（✗ field と重複） |
| k+i+i43（旧ベスト構成） | 13.89 | 11.91 |
| **k+ln+i+i43** | 13.98 | **11.86（新ベスト）** |
| 領域別（covered=+ln / uncovered=k+i+i43） | — | 11.85（誤差級） |

- **field 非カバー 17 坑井では k+i+i43 が圧倒的**（16.89 vs l 系 19-21ft）。i_ の typewell
  処理が offset 無し環境に強い。l 系のドリフトフリー性は field と役割が重複し、
  ブレンド後は価値が残らない。
- 結論: **ln（ノイズなし l_）は最終構成のメンバーとして採用**（11.91 → 11.86）。
  ペアアンサンブル自体は裾を救えない（悪い方向の外れは平均しても外れ）。

## 13. 残っているレバー（未着手）

1. **offset 転写の質の向上（最大の残レバー）**: 現状 along-lateral 線形補間 → 複数 offset の距離重み付き
   2D 空間補間 / 側方 dip 勾配を考慮した整列（DTW 等）。offset が主役なのでここが最も伸びしろがある。
2. carry 累積の残り（i_ で +4.67ft）: scheduled sampling など学習側の工夫。
3. offset 無し坑井（19%）向けの別系統。

（計算資源の追加投入＝アンサンブル拡大は頭打ちと確認済み。）
