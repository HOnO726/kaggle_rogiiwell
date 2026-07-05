# k_offset_attention — 新モデルのアイディア: offset well を「特徴」でなく「memory」として食わせる

> ステータス: 構想段階（実装前）。j_transformer_big（容量スケール実験）の結果待ちと並行して設計。

---

## 1. 動機 — なぜこれが次の一手か

実験履歴（`EXPERIMENTS_SUMMARY.md`）から得た 2 つの事実を掛け合わせる:

1. **offset well が唯一効いた新情報**である。
   手作りの線形補間転写ですら単独 15.8ft と carry(17.7ft) を上回り、
   特徴として学習に入れた i_ は val_tf 10.55 / autoreg 15.22 まで改善した。
   距離 <300ft の offset なら RMSE 8.1ft — **モデルの tf 天井(11.3)より良い**。

2. **手作り特徴はモデルに 6 倍負ける**（g_ の教訓）。
   GR 相関を手作り nn-vote で特徴化したら RMSE 114ft、モデル本体は ~18ft だった。
   「情報の入れ方」を人間が固定するほど損をする、がこのコンペで一貫したパターン。

現在の i_ は offset 情報を **「along-lateral 線形補間 → 1 チャネル(ch16) ＋ 信頼度(ch17)」**
という手作りパイプで潰してから入れている。つまり (1) で見つけた金脈を (2) で戒めた方法で
掘っている。これを解消するのが本実験:

> **offset well の生系列（dip・GR・相対幾何）を typewell と同格の memory として
> cross-attention で直接参照させ、整列・重み付け・複数 offset の統合をモデルに学習させる。**

残レバー筆頭「offset 転写の質の向上」の、最も表現力の高い実装形でもある
（距離重み付き 2D 補間や DTW 整列は、attention が包含できる操作の部分集合）。

---

## 2. 現状の転写パイプが捨てている情報

| 捨てているもの | 線形補間転写 | attention なら |
|---|---|---|
| 複数 offset の不一致 | K=3 を距離重み平均（不一致は消える） | 不一致自体を信号として利用可 |
| 側方の dip 勾配 | u 軸整列のみ（横ずれ無視） | 相対座標 (Δu, Δ側方, Δz) で学習的に整列 |
| offset の GR | 使わない | GR パターン照合で「同じ地層か」を確認できる |
| 転写の非線形性 | 線形補間 1 本 | 局所的な伸縮・断層的ズレに追従 |
| 信頼度の構造 | `cov·exp(-d/500)` の 1 スカラー | 点ごと・照合ごとに暗黙的に推定 |

---

## 3. アーキテクチャ案

### 3.1 全体像（WellDipTransformer の拡張）

```
horizontal (query, T_h≤3072, 18ch)
    │  self-attn + cross-attn
    ├── memory A: typewell        (T_tw≤1024, 4ch)   ← 従来どおり
    └── memory B: offset wells    (T_off≤K×512, 新規) ← 本実験の追加
head → dip_rel(t)
```

- デコーダ層の cross-attention を **2 系統**にする。実装は 2 案:
  - **案 A（推奨・簡単）**: memory A と B を**連結**して 1 本の memory にし、
    source-type embedding（typewell=0 / offset=1..K）を加算。既存
    `nn.TransformerDecoder` を無改造で使える。
  - 案 B: 層内に cross-attn を 2 つ持つカスタム層（typewell → offset の順に直列）。
    表現は綺麗だが実装コスト高。まず案 A で十分。

### 3.2 offset memory のトークン設計（1 点 = 1 トークン）

対象坑井の窓アンカー a を基準に、offset well 上の各点 p を:

| ch | 内容 | 正規化 |
|---|---|---|
| 0 | `dip_resid(p) - dip_at_u(anchor)`（アンカー u 位置での自 dip との差） | /DIP_SCALE |
| 1 | GR（per-well 正規化済み） | 済み |
| 2 | `Δu = u(p) - u(anchor)`（along-lateral 相対位置） | /POS_SCALE |
| 3 | 側方距離（対象 lateral への直交距離、その点での） | /POS_SCALE |
| 4 | `Δz`（TVD 差） | /Z_SCALE |
| 5 | 方位差 cos（掘進方向の一致度） | そのまま |
| 6 | well インデックス（0,1,2 = 近い順）または距離ランク | /K |

- ch0 の「アンカー u 位置での自 dip との差」が肝: 各 offset を**自分自身でアンカー正規化**
  してから見せる。対象窓のアンカー相対ターゲットと同じ座標系に乗り、
  絶対レベルのバイアス問題（anchor_constraint の失敗原因）を回避する。
- Δu を明示チャネルで与えるので、offset memory には positional encoding を**掛けない**
  （系列順序でなく空間位置で照合させたい）。

### 3.3 長さと VRAM

- offset 1 本 ≈ 6000 点は不要。**Δu ∈ [-500ft, +L_ft+500ft] に窓切り → stride 間引きで ≤512 点/本**。
- K=3 で T_off ≤ 1536。memory 合計 ≤ 1024+1536 = 2560。
- cross-attn は T_h×T_mem = 3072×2560。j_ の実測（26M, T_mem=1024 で peak 2.9GB）から
  外挿しても **+1GB 程度 → 4GB 前後**で 5GB 予算内（SDPA 前提）。
  ベースを i_ サイズ(2.68M)に戻せばさらに余裕。**まず i_ サイズ + offset memory で効果を分離**し、
  効いたら j_ の結果に応じてスケールを重ねる。

### 3.4 リーク回避（i_ と同じ規約）

- train ターゲット: offset プール = train（**自己除外**）
- val ターゲット: プール = train のみ（val 同士は見せない）
- test: プール = train 773 本すべて（test の XY は全区間既知なので計算可能）

---

## 4. 学習プロトコル

- 窓・マスク・Type-1/2・drift/jitter 拡張・val 分割（seed 42）はすべて i_ と同一に固定。
  変更は「offset の入れ方」だけ → 効果を単離して比較できる。
- ch16/17（手作り転写特徴）は**残す**。attention が上位互換なら害はなく、
  学習初期のガイドにもなる。ablation はあとで。
- offset が 1 本も無い坑井（19%）: offset memory を空にし、
  memory_key_padding_mask で全マスク（= 実質 typewell only にフォールバック）。
  この坑井群の成績が i_ と同等に保たれることを必ず確認（劣化したら padding 処理のバグを疑う）。

---

## 5. 事前検証（実装前にやる安価なチェック — 5 連敗の教訓）

フル実装（~1-2 日）の前に、半日で前提を確認する:

1. **伸びしろの上限確認**: i_ の val 誤差を「offset 距離ティア別」に分解
   （`f_transformer_driftnoise/diagnose.py` 拡張）。
   - <300ft ティアで i_ の誤差 ≫ 8.1ft（転写単独の質）なら、モデルが offset 情報を
     使い切れていない証拠 → 本実験の期待値が高い。
   - 既に 8ft 近辺なら、伸びしろは「転写の質」でなく別の場所 → 中止判断。
2. **oracle 転写テスト**: 線形補間を距離重み付き 2D 補間・複数 offset 不一致加重に
   置き換えた ch16 で `validate_offset_well.py` を再評価。手作り改良だけで 15.8 → 14ft 台に
   乗るなら、attention 版の下限性能の見積りになる。

---

## 6. 期待値と判定基準

| 指標 | i_ | 期待 |
|---|---|---|
| val_tf（48坑井換算） | 10.55 | 9 台 |
| val_autoreg | 15.22（15.65@48坑井） | **14 未満で採用** |
| + tier ブレンド | 13.78 | 13 前半 |

- offset 信号はドリフトフリーなので、tf だけでなく **carry 累積(+4.67ft) の圧縮**も狙える
  （i_ で既に +6.5→+4.7 に減った延長線）。
- 失敗パターンの想定: attention が offset の「近い点」だけ見て手作り転写と同じ答えに収束
  → ch16/17 と差が出ない。この場合も悪化はしないはずなので、リスクは実装工数のみ。

---

## 7. 実装ステップ（採用時）

1. `dataset.py`: `build_offset_memory(w, anchor, ...)` を追加（窓ごとに offset トークン列を生成）。
   `compute_offset_features` の近傍探索・u 軸整列ロジックを再利用。
2. `model.py`: 案 A（memory 連結 + source-type embedding）。offset 用 projection を追加。
3. `train.py`: collate に offset memory / pad mask を追加。他は i_ と同一。
4. スモーク → VRAM 実測 → フル学習 → diagnose → ブレンド/スタック評価。

## 8. 代替アイディア（本命が外れた場合の控え）

- **k-alt1: rollout 学習（scheduled sampling）** — carry 累積 +4.67ft を直接攻める。
  学習中に一定確率で既知 dip 文脈を「自分の予測」に置換して曝露バイアスを削る。
  drift/jitter 拡張（f_）の学習版強化であり、offset 案と直交（併用可）。
- **k-alt2: 非自己回帰 1 発デコード** — carry を廃止し、坑井全長を offset アンカーで
  グローバルに条件付けて一括予測。carry 誤差はゼロになるが長距離の絶対レベルを
  offset だけで支える必要があり、offset 無し 19% に弱い。offset attention が効いた後の発展形。
