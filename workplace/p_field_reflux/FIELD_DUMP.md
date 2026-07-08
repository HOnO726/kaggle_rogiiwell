# field dump — OK kriging field の事前計算（train/val/test）

OK kriging field（o_gp）を坑井ごとに事前計算して npz に固めるツール群のまとめ。
p_ モデルの入力チャネル（ch16/17）と、三分割 hybrid ブレンドの両方がこれを消費する。

| スクリプト | 対象 | pool | 出力 |
|---|---|---|---|
| `make_field_dump.py` | train 619 + val 154 | train 619（train 坑井は **自己除外 = leave-one-out**、val は 619 全部） | `field_dump.npz` |
| `make_field_dump_test.py` | test（ローカル = サンプル 3 坑井 / Kaggle 本番 = 隠し test） | **全 773 train**（自己除外なし = 本番の正しい構図） | `field_dump_test.npz` |

共通の計算手順（1 坑井あたり）:

1. `candidates()`（m_kriging）: 重心距離 3000ft・方位差 30° 以内の pool 坑井を列挙
2. `project_candidates()`: 対象 frame（u = along-lateral, v = 側方）に投影し
   アンカー u で自値正規化した (F, DV, DU) 行列を作る
3. `ok_predict()`（o_gp, `variogram.json` のバリオグラム使用）を 2 回:
   - `du0=None` → **strict**（u 範囲外に外挿した pool サンプルを実質除外。非カバー点 NaN）
   - `du0=300` → **ext**（外挿サンプルをノイズ膨張 `(du/300)²` で減重して全点埋め）
4. アンカー dip（`dip[ps-1]`。test では `known_dip_resid` 由来）を足して絶対 dip_resid に戻す

## npz キー仕様

| キー | 内容 | 消費者 |
|---|---|---|
| `{wid}_oke` | OK 事後平均 ext（du0=300） | p_ モデル ch16（`attach_field()` 互換） |
| `{wid}_sig` | ext の事後 σ[ft]（較正済み: o_gp/validate_gp） | p_ モデル ch17 = `exp(-σ/10)` |
| `{wid}_oks` | OK 事後平均 strict（**test 版のみ**） | 三分割 hybrid の strict ブレンド |

- 候補ゼロ坑井は全キー全点 NaN（`attach_field` → ch16/17 とも 0 = 「field 無し」で無害）。
- セグメント判定（三分割 hybrid 用）は NaN パターンから導出:
  `strict = ~isnan(oks)` / `外挿のみ = isnan(oks) & ~isnan(oke)` / `候補ゼロ = 全 NaN`。
- train/val 用 `field_dump.npz` に oks が無いのは歴史的経緯（学習入力は ext のみで足りた）。
  val の oks は `o_gp/gp_dump.npz`（`{wid}_oks/_oke/_okv`。**okv = 分散**で sig でない点に注意）にある。

## 三分割 hybrid（採用構成, val 11.40ft）での使い方

```
strict 点   : 0.7·oks + 0.3·(p+k+ln+i+i43)/5
外挿のみ点  : p 単独（field は入力チャネル経由で内在化済み → oke を出力側で混ぜない）
候補ゼロ点  : (k+ln+i+i43)/4（p は field 依存で carry 力が落ちるため外す）
```

## make_field_dump_test.py の実行

```bash
cd p_field_reflux
uv run python make_field_dump_test.py           # 本番構図（pool=773, 自己除外なし）
uv run python make_field_dump_test.py --loo     # 同 well_id を pool から除外 → *_loo.npz
uv run python make_field_dump_test.py --smoke   # pool 60 坑井の動作確認 → *_smoke.npz
```

- 所要時間: **pool 読み込み ~25 秒 + 1 test 坑井 <1 秒**（ローカル 3 坑井で計 ~30 秒）。
  Kaggle 本番で test が数百坑井でも数分オーダー。ボトルネックは feature CSV の読み込み。
- 前提: `data_rogii/features/{train,test}/` が生成済み（make_features）で、
  `o_gp/variogram.json`（train pool 619 から推定）が存在すること。

### ⚠️ ローカルのサンプル test は自己リークする

ローカルの test 3 坑井（000d7d20 / 00bbac68 / 00e12e8b）は **train/val 坑井を test 形式に
複製したもの**。既定（本番構図）では自分自身が pool に入り、dv=0 のサンプルに支配されて
ほぼ真値を返す。スクリプトは重複検出時に warn を出す。**ローカルで field の実力を測る
ときは必ず `--loo`** を使うこと。本番の隠し test は train と重複しないので既定が正しい。

## サニティチェック結果（2026-07-08, 正解 = features/train の dip_resid）

| well | loo strict RMSE | loo ext-only RMSE | prod（自己リーク）strict |
|---|---|---|---|
| 000d7d20 | 5.62 ft (3313 pts) | 4.69 ft (523 pts) | 0.48 ft ← リーク確認 |
| 00bbac68 | 4.29 ft (5446 pts) | 22.11 ft (568 pts) | 0.18 ft |
| 00e12e8b | 4.34 ft (4034 pts) | 1.03 ft (267 pts) | 0.32 ft |

- loo の strict 4〜6ft は val 全体の strict 9.98ft（pt-weighted, 難坑井含む）と整合する
  良カバー坑井の水準。ext-only の 22ft も既知の外挿点の質（16〜26ft）どおり。
- prod の ~0.2〜0.5ft は自己リークの検出そのもの（パイプラインが end-to-end で
  正しく動いている確認になる。本番ではこの経路は存在しない）。

## 提出パイプライン（build_nb）への組み込みメモ

Kaggle notebook は生データしか無い環境で自己完結する必要があるため、本スクリプトを
import するのではなく、同じロジックをセルとして埋め込む:

1. features 生成（e00 相当, test 形式）→ 2. pool = 全 773 train を preload
3. `variogram.json` の中身は定数としてセルに埋め込み（または Dataset 添付）
4. 各 test 坑井に `field_for_test()` 相当 → oks/oke/sig
5. oke/sig → `attach_field` で p_ モデル入力へ / oks → 三分割 hybrid の出力ブレンドへ

必要な追加アセット: `p_/best_model.pt`（既存 4 モデルに追加で 5 個目）と variogram パラメータ。
