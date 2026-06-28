"""make_features.py — ROGII Wellbore Geology 特徴量生成スクリプト

各 well の生データ（``{id}__horizontal_well.csv`` / ``{id}__typewell.csv``）から、
TVT の "dip 残差" を予測するモデル向けの特徴量を計算し、

  - horizontal: 1 well = 1 CSV
  - typewell  : 1 well = 1 CSV

として出力する。詳細は同ディレクトリの ``README.md`` を参照。

設計の根拠（train データ実測）:
  - delta_TVT ≒ -delta_Z が分散の 93.7% を説明 → 幾何ベースラインを明示的に引き、
    残差(dip)だけを学習対象にする。
  - GR 欠損率 ≒ 31% → 補完 + 欠損フラグが前提。
  - dip は water 内で空間変化（XY 一定 dip ベクトルでは R²≈0.33）→ GR↔typewell 照合が必須。
  - PS 以前(中央値 25%)は自分の GR と正解 TVT が揃う → 自己較正データとして残す。

使い方:
  uv run python maker_data/make_features.py                 # train + test 全件
  uv run python maker_data/make_features.py --split test    # test のみ
  uv run python maker_data/make_features.py --limit 5       # 動作確認(先頭5well)
  uv run python maker_data/make_features.py --no-match      # GR最近傍マッチを省略(高速)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# パス設定
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]      # .../kaggle_rogiiwell
DATA_ROOT = REPO_ROOT / "data_rogii"
OUT_ROOT = DATA_ROOT / "features"

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------
# typewell の Geology 名（train horizontal の地層トップ列名と一致）。
# vocab の先頭をこれで固定し、id を安定させる。
GEOLOGY_SEED = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
SMOOTH_WINDOW = 11      # GR 平滑化の窓幅（奇数）
N_NEAREST = 2           # GR 最近傍 typewell 候補数
EPS = 1e-6


# ---------------------------------------------------------------------------
# ユーティリティ
# ---------------------------------------------------------------------------
def find_ps_index(tvt_input: pd.Series) -> int:
    """TVT_input が最初に欠損する行 = Prediction Start (PS) index。

    全行が既知なら len（=予測区間なし）、先頭から欠損なら 0 を返す。
    """
    isna = tvt_input.isna().to_numpy()
    if not isna.any():
        return len(tvt_input)
    return int(np.argmax(isna))


def impute_gr(gr: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """GR を系列順に線形補間し、(補完値, 欠損フラグ) を返す。

    端の連続欠損は前方/後方フィル。全欠損なら 0 埋め。
    """
    missing = gr.isna().to_numpy().astype(np.int8)
    imp = gr.interpolate(method="linear", limit_direction="both")
    if imp.isna().all():
        imp = imp.fillna(0.0)
    else:
        imp = imp.ffill().bfill()
    return imp.to_numpy(dtype=float), missing


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """中央寄せの移動平均（端は縮小窓）。NaN を含まない前提（補完後に呼ぶ）。"""
    if len(x) == 0:
        return x
    s = pd.Series(x)
    return s.rolling(window, center=True, min_periods=1).mean().to_numpy()


def azimuth_sincos(dx: np.ndarray, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """進行方位 atan2(dy, dx) の sin / cos。地質 dip は方向性を持つため。"""
    az = np.arctan2(dy, dx)          # (dx,dy)=(0,0) は 0 → sin0=0, cos0=1
    return np.sin(az), np.cos(az)


def nearest_typewell_tvt(
    h_gr: np.ndarray, tw_gr: np.ndarray, tw_tvt: np.ndarray, k: int = N_NEAREST
) -> tuple[np.ndarray, np.ndarray]:
    """各 horizontal GR に対し、GR が最も近い typewell の TVT を上位 k 件返す。

    "GR projection on TVT track"（GR の形を typewell の TVT 軸に投影）の単純版。
    返り値: (nn_tvt[H,k], nn_gr[H,k])
    """
    H = len(h_gr)
    T = len(tw_gr)
    k = min(k, T)
    diff = np.abs(h_gr[:, None] - tw_gr[None, :])          # (H, T)
    part = np.argpartition(diff, kth=min(k, T - 1), axis=1)[:, :k]
    rows = np.arange(H)[:, None]
    order = np.argsort(diff[rows, part], axis=1)           # 近い順に整列
    idx = part[rows, order]                                # (H, k)
    return tw_tvt[idx], tw_gr[idx]


# ---------------------------------------------------------------------------
# 1 well の処理
# ---------------------------------------------------------------------------
def process_well(
    well_id: str,
    horiz_path: Path,
    tw_path: Path,
    geology_vocab: dict[str, int],
    do_match: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """1 well 分の horizontal / typewell 特徴量 DataFrame と要約 dict を返す。"""
    h = pd.read_csv(horiz_path)
    tw = pd.read_csv(tw_path)
    n_h, n_tw = len(h), len(tw)

    has_tvt = "TVT" in h.columns          # train のみ正解 TVT を持つ

    # ---- GR 正規化スタッツ（horizontal + typewell の非欠損 GR をプール） ----
    gr_pool = np.concatenate([
        h["GR"].to_numpy(dtype=float),
        tw["GR"].to_numpy(dtype=float),
    ])
    gr_pool = gr_pool[~np.isnan(gr_pool)]
    gr_mu = float(gr_pool.mean()) if gr_pool.size else 0.0
    gr_sd = float(gr_pool.std()) if gr_pool.size else 1.0
    if gr_sd < EPS:
        gr_sd = 1.0

    # ====================== horizontal ======================
    MD = h["MD"].to_numpy(dtype=float)
    X = h["X"].to_numpy(dtype=float)
    Y = h["Y"].to_numpy(dtype=float)
    Z = h["Z"].to_numpy(dtype=float)
    tvt_input = h["TVT_input"]

    gr_imp, gr_missing = impute_gr(h["GR"])
    gr_raw = h["GR"].to_numpy(dtype=float)

    # PS 点とアンカー（最後の既知行）
    ps = find_ps_index(tvt_input)
    anchor = max(ps - 1, 0)
    z_anchor = Z[anchor]
    md_anchor = MD[anchor]
    x_anchor = X[anchor]
    y_anchor = Y[anchor]
    tvt_input_np = tvt_input.to_numpy(dtype=float)
    tvt_anchor = tvt_input_np[anchor]
    if np.isnan(tvt_anchor) and has_tvt:
        tvt_anchor = float(h["TVT"].to_numpy(dtype=float)[anchor])
    if np.isnan(tvt_anchor):
        tvt_anchor = 0.0

    # ① 幾何特徴
    dMD = np.diff(MD, prepend=MD[0])
    dX = np.diff(X, prepend=X[0])
    dY = np.diff(Y, prepend=Y[0])
    dZ = np.diff(Z, prepend=Z[0])
    dxy = np.sqrt(dX**2 + dY**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        inc = np.where(np.abs(dMD) > EPS, dZ / dMD, 0.0)  # inclination(垂直成分)
    az_sin, az_cos = azimuth_sincos(dX, dY)
    cum_dxy = np.cumsum(dxy) - np.cumsum(dxy)[anchor]    # アンカーで 0 に揃える

    # ② GR
    gr_norm = (gr_imp - gr_mu) / gr_sd
    dGR = np.diff(gr_imp, prepend=gr_imp[0])
    gr_smooth = rolling_mean(gr_imp, SMOOTH_WINDOW)

    # ④ ベースライン & 既知 dip（train/test 共通で計算可能）
    baseline_tvt = tvt_anchor - (Z - z_anchor)
    known_dip_resid = tvt_input_np - baseline_tvt        # PS 以降は自動で NaN
    is_known = (np.arange(n_h) < ps).astype(np.int8)
    mask_flag = 1 - is_known                              # 予測対象=1, 既知=0

    out_h = {
        "well_id": well_id,
        "row_idx": np.arange(n_h),
        "id": [f"{well_id}_{i}" for i in range(n_h)],
        # 生座標（参照用）
        "MD": MD, "X": X, "Y": Y, "Z": Z,
        # ① 幾何（アンカー基準の相対化）
        "MD_rel": MD - md_anchor,
        "X_rel": X - x_anchor,
        "Y_rel": Y - y_anchor,
        "Z_rel": Z - z_anchor,
        "dMD": dMD, "dX": dX, "dY": dY, "dZ": dZ,
        "dxy": dxy, "inc": inc,
        "az_sin": az_sin, "az_cos": az_cos,
        "cum_dxy": cum_dxy,
        # ② GR
        "GR_raw": gr_raw, "GR": gr_imp, "gr_missing": gr_missing,
        "gr_norm": gr_norm, "dGR": dGR, "GR_smooth": gr_smooth,
        # ④ ベースライン & PS
        "is_known": is_known, "mask_flag": mask_flag, "ps_idx": ps,
        "TVT_input": tvt_input_np,
        "baseline_TVT": baseline_tvt,
        "known_dip_resid": known_dip_resid,
    }

    # ③ GR 最近傍 typewell TVT（cross 特徴の engineered 版）
    if do_match:
        tw_gr_imp_full, _ = impute_gr(tw["GR"])
        tw_tvt_full = tw["TVT"].to_numpy(dtype=float)
        nn_tvt, nn_gr = nearest_typewell_tvt(gr_imp, tw_gr_imp_full, tw_tvt_full)
        for j in range(nn_tvt.shape[1]):
            out_h[f"tw_tvt_nn{j+1}"] = nn_tvt[:, j]
        out_h["tw_gr_nn1"] = nn_gr[:, 0]

    # 目的変数（train のみ。test は空列でスキーマを揃える）
    if has_tvt:
        TVT = h["TVT"].to_numpy(dtype=float)
        dTVT = np.diff(TVT, prepend=TVT[0])
        out_h["TVT"] = TVT
        out_h["dip_resid"] = TVT - baseline_tvt              # ★主目的変数
        out_h["dTVT"] = dTVT
        out_h["dip_resid_step"] = dTVT + dZ                  # 1ステップ dip
    else:
        nan = np.full(n_h, np.nan)
        out_h["TVT"] = nan
        out_h["dip_resid"] = nan
        out_h["dTVT"] = nan
        out_h["dip_resid_step"] = nan

    df_h = pd.DataFrame(out_h)

    # ====================== typewell ======================
    tw_tvt = tw["TVT"].to_numpy(dtype=float)
    tw_gr_raw = tw["GR"].to_numpy(dtype=float)
    tw_gr_imp, tw_gr_missing = impute_gr(tw["GR"])
    tw_dtvt = np.diff(tw_tvt, prepend=tw_tvt[0])
    tw_dgr = np.diff(tw_gr_imp, prepend=tw_gr_imp[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        dgr_dtvt = np.where(np.abs(tw_dtvt) > EPS, tw_dgr / tw_dtvt, 0.0)
    tw_gr_norm = (tw_gr_imp - gr_mu) / gr_sd
    tw_gr_smooth = rolling_mean(tw_gr_imp, SMOOTH_WINDOW)

    geology = tw["Geology"].fillna("").astype(str).str.strip() if "Geology" in tw.columns \
        else pd.Series([""] * n_tw)
    geo_id = np.empty(n_tw, dtype=np.int32)
    for i, name in enumerate(geology):
        if name == "":
            geo_id[i] = -1
            continue
        if name not in geology_vocab:
            geology_vocab[name] = len(geology_vocab)
        geo_id[i] = geology_vocab[name]

    df_tw = pd.DataFrame({
        "well_id": well_id,
        "tw_idx": np.arange(n_tw),
        "TVT": tw_tvt,
        "GR_raw": tw_gr_raw,
        "GR": tw_gr_imp,
        "gr_missing": tw_gr_missing,
        "gr_norm": tw_gr_norm,
        "dTVT": tw_dtvt,
        "dGR": tw_dgr,
        "dGR_dTVT": dgr_dtvt,
        "GR_smooth": tw_gr_smooth,
        "Geology": geology.to_numpy(),
        "geology_id": geo_id,
    })

    summary = {
        "well_id": well_id,
        "n_horiz": n_h,
        "n_typewell": n_tw,
        "ps_idx": ps,
        "n_known": int(is_known.sum()),
        "n_predict": int(mask_flag.sum()),
        "gr_missing_frac_h": float(gr_missing.mean()),
        "gr_missing_frac_tw": float(tw_gr_missing.mean()),
        "gr_mu": gr_mu,
        "gr_sd": gr_sd,
        "tvt_anchor": float(tvt_anchor),
        "has_target": bool(has_tvt),
    }
    return df_h, df_tw, summary


# ---------------------------------------------------------------------------
# split 単位の処理
# ---------------------------------------------------------------------------
def collect_wells(split_dir: Path) -> list[tuple[str, Path, Path]]:
    """split ディレクトリから (well_id, horiz_path, tw_path) の一覧を返す。"""
    wells = []
    for hp in sorted(split_dir.glob("*__horizontal_well.csv")):
        well_id = hp.name.split("__")[0]
        twp = split_dir / f"{well_id}__typewell.csv"
        if twp.exists():
            wells.append((well_id, hp, twp))
    return wells


def run_split(split: str, limit: int | None, do_match: bool,
              geology_vocab: dict[str, int]) -> list[dict]:
    src = DATA_ROOT / split
    if not src.exists():
        print(f"[skip] {src} が存在しません")
        return []
    out_h_dir = OUT_ROOT / split / "horizontal"
    out_tw_dir = OUT_ROOT / split / "typewell"
    out_h_dir.mkdir(parents=True, exist_ok=True)
    out_tw_dir.mkdir(parents=True, exist_ok=True)

    wells = collect_wells(src)
    if limit:
        wells = wells[:limit]
    print(f"[{split}] {len(wells)} wells を処理")

    summaries = []
    for well_id, hp, twp in tqdm(wells, desc=f"{split}"):
        try:
            df_h, df_tw, summ = process_well(well_id, hp, twp, geology_vocab, do_match)
        except Exception as e:  # 1 well の失敗で全体を止めない
            print(f"[warn] {well_id} の処理に失敗: {e}")
            continue
        summ["split"] = split
        df_h.to_csv(out_h_dir / f"{well_id}__horizontal.csv", index=False)
        df_tw.to_csv(out_tw_dir / f"{well_id}__typewell.csv", index=False)
        summaries.append(summ)
    return summaries


def main():
    ap = argparse.ArgumentParser(description="ROGII 特徴量生成")
    ap.add_argument("--split", choices=["train", "test", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None, help="先頭 N well のみ処理(動作確認用)")
    ap.add_argument("--no-match", action="store_true", help="GR最近傍 typewell マッチを省略")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    geology_vocab: dict[str, int] = {name: i for i, name in enumerate(GEOLOGY_SEED)}

    splits = ["train", "test"] if args.split == "both" else [args.split]
    all_summ: list[dict] = []
    for sp in splits:
        all_summ += run_split(sp, args.limit, not args.no_match, geology_vocab)

    # メタ情報を保存
    if all_summ:
        pd.DataFrame(all_summ).to_csv(OUT_ROOT / "well_summary.csv", index=False)
    (OUT_ROOT / "geology_vocab.json").write_text(
        json.dumps(geology_vocab, ensure_ascii=False, indent=2)
    )
    print(f"\n完了: {len(all_summ)} wells")
    print(f"  出力先     : {OUT_ROOT}")
    print(f"  geology語彙: {len(geology_vocab)} 種  -> geology_vocab.json")
    print(f"  要約       : well_summary.csv")


if __name__ == "__main__":
    main()
