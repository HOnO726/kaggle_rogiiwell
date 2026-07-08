"""dataset.py — 再アンカー＋ランダム窓の Dataset（p_field_reflux 版）

k_offset_attention の dataset.py の **ch16/17 を OK kriging field に置換**したもの
（ROADMAP レバー2「field をモデルへ還流して再学習」）:
  - ch16: 手作り K=3 平均転写 dip → **OK kriging の field 予測**（o_gp, アンカー相対）。
    冗長減重済み・全候補坑井を使う空間場（field 単独 strict 9.98ft ≫ 転写 15.8ft）。
  - ch17: 定数の offset 距離信頼度 → **点ごとの exp(-σ_OK/FIELD_SIG0)**。
    σ_OK は 0-10ft 帯でほぼ完全較正済み（o_gp/validate_gp）→ そのまま信頼度になる。
  - field は make_field_dump.py で事前計算（train 坑井は **leave-one-out**）し、
    attach_field(store, npz) で埋める。
  - offset memory（生系列 cross-attention）と ch0-15 は k_ と同一。
「手作りで潰さず生で見せる」原理の field 版。比較基準: k_ 単体 14.44ft（同一 val）。

make_features.py が出力した特徴 CSV を読み、TVT の dip 残差を予測する学習窓を生成する。

中心となる考え方（CLAUDE.md / 設計議論より）:
  - 各窓に **アンカー a**（窓内の最後の既知点）を置き、ターゲットを
        dip_rel(t) = dip_resid(t) - dip_resid(a)
    とする（= a を基準にした相対 dip）。窓をどこで切っても成立し、
    窓境界でしかドリフトが生じない。
  - 既知区間 [s, a] には真の dip を入力チャネル `dip_ctx` として与える（自己較正）。
  - 予測区間 (a, e) で損失を計算する（mask_flag==1）。

窓タイプ:
  - Type-1: 真の PS をアンカーにする窓（既知 prefix が実データ）→ 自己較正を学ぶ
  - Type-2: 予測区間内の任意点をアンカーにする窓 → 推論スライドを再現

正規化:
  - GR は make_features 側で per-well 正規化済み（gr_norm）
  - 非 GR は固定スケール（POS/Z/TVT/DIP）＋ 一部 global std（feature_stats.json）
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# パス / 次元
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
FEAT_ROOT = REPO_ROOT / "data_rogii" / "features"
STATS_PATH = Path(__file__).resolve().parent / "feature_stats.json"

HORIZ_DIM = 18      # horizontal 入力特徴次元（下の build_window と一致）。
                    # ch15=gr_rel, ch16=OK kriging field(anchor相対), ch17=exp(-σ_OK/SIG0)
TYPEWELL_DIM = 4    # typewell 入力特徴次元

FIELD_SIG0 = 10.0   # ch17 信頼度の σ 減衰スケール[ft]（σ_OK は較正済み: o_gp/validate_gp）

GR_REL_TAU = 8.0    # GR 信頼度の減衰スケール[サンプル]。最近傍観測点から離れるほど exp 減衰

# ---------------------------------------------------------------------------
# 近傍 offset well（空間的に近接・平行な既知坑井）の dip 転写設定
#   空間チェックで坑井は密に平行配置と判明。近接offsetのdipは対象dipの強い予測子
#   (validate_offset_well: 単独15.8ft<carry17.7, ブレンド14.2ft)。ドリフトフリーな新情報。
# ---------------------------------------------------------------------------
OFF_DMAX = 1500.0    # offset 候補の最大重心距離[ft]
OFF_AZMAX = 30.0     # 方位差の上限[deg]（平行掘削のみ採用）
OFF_K = 3            # 使う offset well 数（近い順に平均）
OFF_CONF_D0 = 500.0  # 信頼度 exp(-dist/D0) の距離スケール[ft]

# ---------------------------------------------------------------------------
# offset memory（k_offset_attention の新規部分, IDEA.md §3.2-3.3）
#   offset well の生系列を cross-attention の memory トークンとして与える。
#   1 点 = 1 トークン（7ch）。窓の u 範囲 ±マージンに切り出し、間引きで
#   1 本あたり ≤OFF_TOK_PER_WELL 点。K=3 本で T_off ≤ 1536。
# ---------------------------------------------------------------------------
OFF_MEM_DIM = 7          # トークン特徴次元（build_offset_memory と一致）
OFF_TOK_PER_WELL = 512   # offset 1 本あたりの最大トークン数
OFF_U_MARGIN = 500.0     # 窓の u 範囲に足すマージン[ft]

# ---------------------------------------------------------------------------
# 正規化スケール（feet ベースの固定値）
# ---------------------------------------------------------------------------
POS_SCALE = 1000.0   # X_rel, Y_rel, cum_dxy
Z_SCALE = 100.0      # Z_rel
TVT_SCALE = 1000.0   # typewell TVT_rel
DIP_SCALE = 100.0    # dip 残差（ターゲット・dip 特徴）
CAND_CLIP = 500.0    # typewell 最近傍候補 dip のクリップ範囲(ft)
DGRDTVT_CLIP = 8.0   # 正規化後 dGR_dTVT のクリップ


# ---------------------------------------------------------------------------
# ユーティリティ
# ---------------------------------------------------------------------------
def _rolling_mean(x: np.ndarray, window: int = 11) -> np.ndarray:
    if len(x) == 0:
        return x
    return pd.Series(x).rolling(window, center=True, min_periods=1).mean().to_numpy()


def _gr_reliability(missing: np.ndarray, tau: float = GR_REL_TAU) -> np.ndarray:
    """補完 GR の信頼度 gr_rel∈(0,1] を返す。

    missing==0（観測）の点は 1.0。欠損点は最近傍の観測点までの距離 d を使い
    exp(-d/tau) で減衰（ギャップが深いほど 0 に近づく）。線形補間の二値フラグでは
    表せない「補間信頼度の勾配」を連続値で与え、GR 由来特徴を割り引かせる。
    """
    n = len(missing)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    obs = np.where(missing < 0.5)[0]
    if len(obs) == 0:
        return np.zeros(n, dtype=np.float32)      # 全欠損 → 信頼度 0
    pos = np.arange(n)
    j = np.searchsorted(obs, pos)
    left = np.where(j > 0, pos - obs[np.clip(j - 1, 0, len(obs) - 1)], n)
    right = np.where(j < len(obs), obs[np.clip(j, 0, len(obs) - 1)] - pos, n)
    dist = np.minimum(left, right).astype(np.float32)
    return np.exp(-dist / tau).astype(np.float32)


def compute_feature_stats(well_ids: list[str], sample: int = 60) -> dict:
    """train 坑井から global std（dz, dgr_norm, dgr_dtvt）を計算し JSON 保存。"""
    dz, dgr, dgrdtvt = [], [], []
    for wid in well_ids[:sample]:
        h = pd.read_csv(FEAT_ROOT / "train" / "horizontal" / f"{wid}__horizontal.csv",
                        usecols=["Z", "gr_norm"])
        dz.append(np.diff(h["Z"].to_numpy(dtype=np.float64)))
        dgr.append(np.diff(h["gr_norm"].to_numpy(dtype=np.float64)))
        t = pd.read_csv(FEAT_ROOT / "train" / "typewell" / f"{wid}__typewell.csv",
                        usecols=["dGR_dTVT"])
        dgrdtvt.append(t["dGR_dTVT"].to_numpy(dtype=np.float64))
    stats = {
        "dz_std": float(np.concatenate(dz).std()) or 1.0,
        "dgr_std": float(np.concatenate(dgr).std()) or 1.0,
        "dgrdtvt_std": float(np.concatenate(dgrdtvt).std()) or 1.0,
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2))
    return stats


def load_feature_stats(well_ids: list[str] | None = None) -> dict:
    if STATS_PATH.exists():
        return json.loads(STATS_PATH.read_text())
    if well_ids is None:
        raise FileNotFoundError(f"{STATS_PATH} が無く、well_ids も未指定")
    return compute_feature_stats(well_ids)


# ---------------------------------------------------------------------------
# 1 坑井分の配列をメモリ常駐させるコンテナ
# ---------------------------------------------------------------------------
class WellArrays:
    """1 坑井の必要列を float32 numpy 配列で保持（RAM プリロード用）。"""

    __slots__ = ("wid", "n", "ps", "X", "Y", "Z", "cum", "gr_norm", "gr_missing",
                 "gr_rel", "az_sin", "az_cos", "dZ", "dgr_norm", "gr_smooth",
                 "baseline", "dip", "nn1", "nn2",
                 "off_dip", "off_dist", "off_cov", "u", "off_srcs",
                 "field_dip", "field_sig",
                 "tw_gr", "tw_dgrdtvt", "tw_gr_smooth", "tw_tvt", "tw_n")

    def __init__(self, wid: str, split: str, is_test: bool):
        h = pd.read_csv(FEAT_ROOT / split / "horizontal" / f"{wid}__horizontal.csv")
        tw = pd.read_csv(FEAT_ROOT / split / "typewell" / f"{wid}__typewell.csv")
        self.wid = wid
        self.n = len(h)
        self.ps = int(h["ps_idx"].iloc[0])

        f32 = lambda s: h[s].to_numpy(dtype=np.float32)
        self.X = f32("X"); self.Y = f32("Y"); self.Z = f32("Z")
        self.cum = f32("cum_dxy")
        self.gr_norm = f32("gr_norm")
        self.gr_missing = f32("gr_missing")
        self.gr_rel = _gr_reliability(self.gr_missing)   # 補完 GR の連続信頼度
        self.az_sin = f32("az_sin"); self.az_cos = f32("az_cos")
        self.baseline = f32("baseline_TVT")
        self.nn1 = f32("tw_tvt_nn1"); self.nn2 = f32("tw_tvt_nn2")
        # dip: train/val は正解 dip_resid、test は既知区間のみの known_dip_resid
        self.dip = h["known_dip_resid" if is_test else "dip_resid"].to_numpy(dtype=np.float32)
        # 派生
        self.dZ = np.diff(self.Z, prepend=self.Z[0]).astype(np.float32)
        self.dgr_norm = np.diff(self.gr_norm, prepend=self.gr_norm[0]).astype(np.float32)
        self.gr_smooth = _rolling_mean(self.gr_norm).astype(np.float32)

        self.tw_n = len(tw)
        self.tw_gr = tw["gr_norm"].to_numpy(dtype=np.float32)
        self.tw_dgrdtvt = tw["dGR_dTVT"].to_numpy(dtype=np.float32)
        self.tw_tvt = tw["TVT"].to_numpy(dtype=np.float32)
        self.tw_gr_smooth = _rolling_mean(self.tw_gr).astype(np.float32)

        # 近傍 offset well 特徴（compute_offset_features で後から埋める。既定は「offset無し」）
        self.off_dip = np.zeros(self.n, dtype=np.float32)   # 転写 dip（anchor 相対は build_window で）
        self.off_dist = np.float32(OFF_DMAX)                # 最近傍 offset までの距離
        self.off_cov = np.float32(0.0)                      # offset 有無フラグ
        # offset memory 用（compute_offset_features で埋める）
        self.u = None          # 自坑井 along-lateral 座標 u = X·cosθ + Y·sinθ
        self.off_srcs = []     # 近傍 offset の生系列（u ソート済み dict のリスト, 近い順）
        # OK kriging field（attach_field で埋める。既定は「field 無し」= ch16/17 とも 0）
        self.field_dip = np.full(self.n, np.nan, dtype=np.float32)   # 事後平均（ext, du0 減重済み）
        self.field_sig = np.full(self.n, np.nan, dtype=np.float32)   # 事後 σ[ft]


def preload_wells(well_ids: list[str], split: str, is_test: bool = False) -> dict:
    store = {}
    for wid in well_ids:
        try:
            store[wid] = WellArrays(wid, split, is_test)
        except Exception as e:
            print(f"[warn] preload 失敗 {wid}: {e}")
    return store


def attach_field(store: dict, npz_path: Path) -> int:
    """make_field_dump.py の出力から field_dip/field_sig を埋める。返り値=カバー坑井数。

    dump に無い坑井（候補ゼロ）は NaN のまま → build_window で ch16/17 とも 0（無害）。
    リーク回避は dump 生成側で担保（train 坑井は leave-one-out で計算済み）。
    """
    z = np.load(npz_path)
    n_cov = 0
    for wid, w in store.items():
        if f"{wid}_oke" in z.files:
            w.field_dip = z[f"{wid}_oke"].astype(np.float32)
            w.field_sig = z[f"{wid}_sig"].astype(np.float32)
            if not np.all(np.isnan(w.field_dip)):
                n_cov += 1
    return n_cov


# ---------------------------------------------------------------------------
# 近傍 offset well の dip 転写（空間特徴）
# ---------------------------------------------------------------------------
def _well_az(x: np.ndarray, y: np.ndarray) -> float:
    return math.atan2(float(y[-1] - y[0]), float(x[-1] - x[0]))


def compute_offset_features(targets: dict, pool: dict, exclude_self: bool = False,
                            dmax: float = OFF_DMAX, azmax: float = OFF_AZMAX,
                            k: int = OFF_K) -> int:
    """targets 各坑井に、近接・平行な pool 坑井(dip既知)の dip を along-lateral 座標
    u = X*cos(az)+Y*sin(az) で線形補間・平均転写して off_dip/off_dist/off_cov を埋める。

    k_offset_attention 追加分: 転写（ch16/17 用）に加え、選ばれた offset の
    **生系列**（u ソート済みの dip/GR/幾何）を w.off_srcs に保存する。
    build_offset_memory が窓ごとにここから memory トークンを切り出す。

    リーク回避: 呼び出し側で pool を適切に選ぶ（train ターゲット→train, exclude_self=True /
    val ターゲット→train のみ / test→全 train）。返り値は offset を得た坑井数。
    """
    pids = list(pool)
    if not pids:
        return 0
    pc = np.array([[float(pool[w].X.mean()), float(pool[w].Y.mean())] for w in pids])
    paz = np.array([_well_az(pool[w].X, pool[w].Y) for w in pids])
    n_cov = 0
    for wid, w in targets.items():
        az = _well_az(w.X, w.Y)
        ca, sa = math.cos(az), math.sin(az)
        w.u = (w.X * ca + w.Y * sa).astype(np.float32)   # 自坑井の u（memory 切り出しで使用）
        xc, yc = float(w.X.mean()), float(w.Y.mean())
        d = np.hypot(pc[:, 0] - xc, pc[:, 1] - yc)
        adiff = np.abs(np.degrees(paz - az)) % 360.0
        adiff = np.minimum(adiff, 360.0 - adiff)
        ok = (d < dmax) & (adiff < azmax)
        if exclude_self:
            for i, pid in enumerate(pids):
                if pid == wid:
                    ok[i] = False
        idx = np.where(ok)[0]
        if len(idx) == 0:
            continue                       # 既定（off無し）のまま
        idx = idx[np.argsort(d[idx])][:k]
        vt_med = float(np.median(-w.X * sa + w.Y * ca))  # 対象 lateral の側方座標の代表値
        ut = w.u
        ests = []
        srcs = []
        for rank, i in enumerate(idx):
            po = pool[pids[i]]
            uo = po.X * ca + po.Y * sa
            order = np.argsort(uo)
            ests.append(np.interp(ut, uo[order], po.dip[order]))
            # ---- 生系列を u ソート・NaN dip 除去で保存（memory トークン素材） ----
            uo_s = uo[order]
            dip_s = po.dip[order]
            valid = ~np.isnan(dip_s)
            if valid.sum() >= 2:
                vo_s = (-po.X * sa + po.Y * ca)[order]
                srcs.append({
                    "u": uo_s[valid].astype(np.float32),
                    "dip": dip_s[valid].astype(np.float32),
                    "gr": po.gr_norm[order][valid].astype(np.float32),
                    "z": po.Z[order][valid].astype(np.float32),
                    "dv": (vo_s[valid] - vt_med).astype(np.float32),  # 側方距離（符号付き）
                    "azcos": float(math.cos(math.radians(adiff[i]))),
                    "rank": float(rank),
                })
        w.off_srcs = srcs
        w.off_dip = np.nanmean(np.stack(ests), axis=0).astype(np.float32)
        w.off_dist = np.float32(d[idx[0]])
        w.off_cov = np.float32(1.0)
        n_cov += 1
    return n_cov


# ---------------------------------------------------------------------------
# offset memory トークンの構築（窓ごと, IDEA.md §3.2）
# ---------------------------------------------------------------------------
def build_offset_memory(w: WellArrays, s: int, e: int, a: int,
                        max_tok_per_well: int = OFF_TOK_PER_WELL) -> np.ndarray:
    """窓 [s,e)・アンカー a の offset memory トークン (T_off, OFF_MEM_DIM) を返す。

    各 offset を「アンカー u 位置での自 dip」で正規化（ch0）→ 対象窓のアンカー相対
    ターゲットと同じ座標系に乗せ、絶対レベルのバイアス問題を回避する。
    Δu を明示チャネルで与えるため positional encoding は掛けない（モデル側も同様）。
    offset が無い坑井は (0, OFF_MEM_DIM) を返す → collate/model 側で全パディング扱い。
    """
    if not w.off_srcs:
        return np.zeros((0, OFF_MEM_DIM), dtype=np.float32)
    ua = float(w.u[a])
    umin = float(w.u[s:e].min()) - OFF_U_MARGIN
    umax = float(w.u[s:e].max()) + OFF_U_MARGIN
    za = float(w.Z[a])
    clip = CAND_CLIP / DIP_SCALE
    toks = []
    for src in w.off_srcs:
        u = src["u"]
        lo, hi = int(np.searchsorted(u, umin)), int(np.searchsorted(u, umax))
        if hi - lo < 2:
            continue                      # 窓の u 範囲に offset 点が無い
        sel = np.arange(lo, hi)
        if len(sel) > max_tok_per_well:
            sel = sel[np.linspace(0, len(sel) - 1, max_tok_per_well).round().astype(int)]
        dip_at_a = float(np.interp(ua, u, src["dip"]))   # offset 自身のアンカー u での dip
        t = np.zeros((len(sel), OFF_MEM_DIM), dtype=np.float32)
        t[:, 0] = np.clip((src["dip"][sel] - dip_at_a) / DIP_SCALE, -clip, clip)
        t[:, 1] = src["gr"][sel]
        t[:, 2] = (u[sel] - ua) / POS_SCALE
        t[:, 3] = src["dv"][sel] / POS_SCALE
        t[:, 4] = (src["z"][sel] - za) / Z_SCALE
        t[:, 5] = src["azcos"]
        t[:, 6] = src["rank"] / OFF_K
        toks.append(t)
    if not toks:
        return np.zeros((0, OFF_MEM_DIM), dtype=np.float32)
    return np.concatenate(toks, axis=0)


# ---------------------------------------------------------------------------
# 窓の特徴量構築（学習・推論で共通利用）
# ---------------------------------------------------------------------------
def build_window(w: WellArrays, s: int, e: int, a: int, stats: dict, tw_max: int,
                 dip_drift_ft: float = 0.0, dip_jitter_ft: float = 0.0, rng=None):
    """窓 [s,e) ・アンカー a から (horiz_feat, typewell_feat, target, loss_mask) を作る。

    target / loss_mask は正規化 dip スケール。推論では target/mask は無視してよい。

    ② carry ドリフト augmentation（dip_drift_ft/dip_jitter_ft>0 かつ rng 指定時のみ）:
      既知 dip 文脈とアンカー dip_a に摂動を与え、本番推論で生じる
      「ずれたアンカー＋ノイズ既知文脈」を学習時に再現する。
        - delta : 窓共通の定数オフセット（累積ドリフト）。dip_ctx 上では相殺し、
                  typewell 候補/cross-attention 経由でのみ可観測 → 自己補正を学ぶ。
        - jitter: 点ごとの局所ノイズ。既知 dip を盲信させず GR 相関に頼らせる。
      target は真値 dip 基準（摂動アンカー相対）に保つ。
    """
    sl = slice(s, e)
    Lw = e - s
    idx = np.arange(s, e)

    Xa, Ya, Za, cda = w.X[a], w.Y[a], w.Z[a], w.cum[a]
    base = w.baseline[sl]
    dip_win = w.dip[sl]
    a_loc = a - s
    dip_a_true = float(dip_win[a_loc]) if not np.isnan(dip_win[a_loc]) else 0.0
    if (dip_drift_ft > 0.0 or dip_jitter_ft > 0.0) and rng is not None:
        delta = float(rng.normal(0.0, dip_drift_ft))
        jitter = rng.normal(0.0, dip_jitter_ft, size=Lw).astype(np.float32)
        dip_known_pert = dip_win + delta + jitter
        dip_a = float(dip_known_pert[a_loc]) if not np.isnan(dip_known_pert[a_loc]) else dip_a_true
    else:
        dip_known_pert = dip_win
        dip_a = dip_a_true

    feat = np.zeros((Lw, HORIZ_DIM), dtype=np.float32)
    feat[:, 0] = (w.X[sl] - Xa) / POS_SCALE
    feat[:, 1] = (w.Y[sl] - Ya) / POS_SCALE
    feat[:, 2] = (w.Z[sl] - Za) / Z_SCALE
    feat[:, 3] = (w.cum[sl] - cda) / POS_SCALE
    feat[:, 4] = w.az_sin[sl]
    feat[:, 5] = w.az_cos[sl]
    feat[:, 6] = w.dZ[sl] / stats["dz_std"]
    feat[:, 7] = w.gr_norm[sl]
    feat[:, 8] = w.gr_missing[sl]
    feat[:, 9] = w.dgr_norm[sl] / stats["dgr_std"]
    feat[:, 10] = w.gr_smooth[sl]
    # typewell 最近傍候補（絶対 TVT の錨）。補完 GR から拾った候補は信用できないので
    # gr_rel で 0（=アンカー dip と同じ＝錨情報なし）へ減衰させる。
    gr_rel = w.gr_rel[sl]
    cand1 = np.clip(w.nn1[sl] - base, -CAND_CLIP, CAND_CLIP)
    cand2 = np.clip(w.nn2[sl] - base, -CAND_CLIP, CAND_CLIP)
    feat[:, 11] = ((cand1 - dip_a) / DIP_SCALE) * gr_rel
    feat[:, 12] = ((cand2 - dip_a) / DIP_SCALE) * gr_rel
    # 既知 dip チャネル（idx<=a のみ。学習時は摂動 dip、val/test は真値）
    known = idx <= a
    dip_ctx = np.zeros(Lw, dtype=np.float32)
    dip_ctx[known] = (np.nan_to_num(dip_known_pert[known]) - dip_a) / DIP_SCALE
    feat[:, 13] = dip_ctx
    mask_flag = (idx > a).astype(np.float32)
    feat[:, 14] = mask_flag
    feat[:, 15] = gr_rel       # GR 信頼度（観測=1, 補間が深いほど→0）
    # OK kriging field（アンカー相対）。ドリフトフリーな空間予測子（field 単独 strict 9.98ft）。
    # アンカー値 or 全点 NaN（候補ゼロ坑井）→ ch16/17 とも 0 = 「field 無し」で無害。
    fld = w.field_dip[sl]
    fld_a = float(w.field_dip[a])
    if math.isnan(fld_a):
        feat[:, 16] = 0.0
        feat[:, 17] = 0.0
    else:
        f_ok = ~np.isnan(fld)
        rel = np.where(f_ok, fld - fld_a, 0.0)
        feat[:, 16] = np.clip(rel / DIP_SCALE, -CAND_CLIP / DIP_SCALE, CAND_CLIP / DIP_SCALE)
        # 点ごとの field 信頼度。σ_OK は較正済みなので exp(-σ/SIG0) が実誤差の単調写像になる。
        sig = w.field_sig[sl]
        conf = np.where(f_ok & ~np.isnan(sig), np.exp(-np.nan_to_num(sig) / FIELD_SIG0), 0.0)
        feat[:, 17] = conf

    # ターゲット（窓相対 dip）。予測区間のみ損失。
    target = (np.nan_to_num(dip_win) - dip_a) / DIP_SCALE
    loss_mask = mask_flag.copy()
    # 予測区間でも dip が NaN（test）の位置は損失対象外
    loss_mask[np.isnan(dip_win)] = 0.0

    # ---- typewell ----
    Ttw = w.tw_n
    if Ttw > tw_max:
        tw_idx = np.linspace(0, Ttw - 1, tw_max).round().astype(int)
    else:
        tw_idx = np.arange(Ttw)
    tvt_a = float(base[a - s] + dip_a)  # アンカー地点の絶対 TVT
    twf = np.zeros((len(tw_idx), TYPEWELL_DIM), dtype=np.float32)
    twf[:, 0] = w.tw_gr[tw_idx]
    twf[:, 1] = np.clip(w.tw_dgrdtvt[tw_idx] / stats["dgrdtvt_std"], -DGRDTVT_CLIP, DGRDTVT_CLIP)
    twf[:, 2] = w.tw_gr_smooth[tw_idx]
    twf[:, 3] = (w.tw_tvt[tw_idx] - tvt_a) / TVT_SCALE

    return feat, twf, target, loss_mask


# ---------------------------------------------------------------------------
# 学習 / 検証 Dataset
# ---------------------------------------------------------------------------
class WindowDataset(Dataset):
    """再アンカー窓を生成する map-style Dataset。

    mode='train': 各 __getitem__ でランダム窓（Type-1/Type-2）。
    mode='val'  : 真の PS をアンカーにした決定的窓（test を模倣）を 1 坑井 1 窓。
    """

    def __init__(self, store: dict, stats: dict, mode: str = "train",
                 L: int = 1536, tw_max: int = 1024,
                 min_known: int = 64, min_pred: int = 64,
                 type1_prob: float = 0.34, val_known_len: int = 256,
                 dip_drift_ft: float = 0.0, dip_jitter_ft: float = 0.0,
                 seed: int = 0):
        assert mode in ("train", "val")
        self.store = store
        self.stats = stats
        self.mode = mode
        self.L = L
        self.tw_max = tw_max
        self.min_known = min_known
        self.min_pred = min_pred
        self.type1_prob = type1_prob
        self.val_known_len = val_known_len
        self.dip_drift_ft = dip_drift_ft      # ② Type-2 窓の carry オフセット σ[ft]
        self.dip_jitter_ft = dip_jitter_ft    # ② Type-2 窓の局所ノイズ σ[ft]
        self.rng = np.random.default_rng(seed)

        # 短すぎる / 予測区間が無い坑井を除外
        usable = []
        for wid, w in store.items():
            if w.n < min_known + min_pred:
                continue
            if mode == "val" and (w.ps < min_known or w.n - w.ps < min_pred):
                continue
            usable.append(wid)

        if mode == "train":
            # 1 epoch の窓数を坑井長 ∝ で配分（全域カバー）
            self.samples = []
            for wid in usable:
                n_win = max(1, int(np.ceil(store[wid].n / (L * 0.5))))
                self.samples.extend([wid] * min(n_win, 24))
        else:
            self.samples = usable

    def __len__(self):
        return len(self.samples)

    def _choose_train_window(self, w: WellArrays):
        n, L = w.n, min(self.L, w.n)
        use_type1 = (self.rng.random() < self.type1_prob) and (w.ps >= self.min_known) \
            and (n - w.ps >= self.min_pred)
        if use_type1:
            a = w.ps - 1
            max_known = min(a + 1, L - self.min_pred)
            known_len = int(self.rng.integers(self.min_known, max_known + 1))
            s = a - known_len + 1
            e = min(n, s + L)
        else:
            s = int(self.rng.integers(0, n - L + 1)) if n > L else 0
            e = min(n, s + L)
            max_known = (e - s) - self.min_pred
            known_len = int(self.rng.integers(self.min_known, max_known + 1))
            a = s + known_len - 1
        return s, e, a, use_type1

    def _choose_val_window(self, w: WellArrays):
        a = w.ps - 1
        known_len = min(w.ps, self.val_known_len)
        s = a - known_len + 1
        pred_len = min(w.n - (a + 1), self.L - known_len)
        e = a + 1 + pred_len
        return s, e, a

    def __getitem__(self, i: int):
        w = self.store[self.samples[i]]
        if self.mode == "train":
            s, e, a, use_type1 = self._choose_train_window(w)
            # Type-1（真の PS アンカー＝本番1窓目, 既知文脈は真値）はノイズ無し。
            # Type-2（内部アンカー＝carry 相当）にだけドリフトノイズを与える。
            drift = 0.0 if use_type1 else self.dip_drift_ft
            jitter = 0.0 if use_type1 else self.dip_jitter_ft
            feat, twf, target, loss_mask = build_window(
                w, s, e, a, self.stats, self.tw_max,
                dip_drift_ft=drift, dip_jitter_ft=jitter, rng=self.rng)
        else:
            s, e, a = self._choose_val_window(w)
            feat, twf, target, loss_mask = build_window(w, s, e, a, self.stats, self.tw_max)
        offmem = build_offset_memory(w, s, e, a)
        return {
            "horiz": torch.from_numpy(feat),
            "typewell": torch.from_numpy(twf),
            "offmem": torch.from_numpy(offmem),
            "target": torch.from_numpy(target),
            "loss_mask": torch.from_numpy(loss_mask),
        }


# ---------------------------------------------------------------------------
# collate（バッチ内パディング）
# ---------------------------------------------------------------------------
def collate_fn(batch: list[dict]) -> dict:
    B = len(batch)
    Th = max(b["horiz"].shape[0] for b in batch)
    Tw = max(b["typewell"].shape[0] for b in batch)
    To = max(b["offmem"].shape[0] for b in batch)   # 全員 offset 無しなら 0（モデル側で許容）

    horiz = torch.zeros(B, Th, HORIZ_DIM)
    typewell = torch.zeros(B, Tw, TYPEWELL_DIM)
    offmem = torch.zeros(B, To, OFF_MEM_DIM)
    target = torch.zeros(B, Th)
    loss_mask = torch.zeros(B, Th)
    horiz_pad = torch.ones(B, Th, dtype=torch.bool)      # True=padding
    typewell_pad = torch.ones(B, Tw, dtype=torch.bool)
    offmem_pad = torch.ones(B, To, dtype=torch.bool)

    for i, b in enumerate(batch):
        lh, lw, lo = b["horiz"].shape[0], b["typewell"].shape[0], b["offmem"].shape[0]
        horiz[i, :lh] = b["horiz"]
        typewell[i, :lw] = b["typewell"]
        offmem[i, :lo] = b["offmem"]
        target[i, :lh] = b["target"]
        loss_mask[i, :lh] = b["loss_mask"]
        horiz_pad[i, :lh] = False
        typewell_pad[i, :lw] = False
        offmem_pad[i, :lo] = False

    return {
        "horiz": horiz, "typewell": typewell, "offmem": offmem,
        "target": target, "loss_mask": loss_mask,
        "horiz_pad": horiz_pad, "typewell_pad": typewell_pad,
        "offmem_pad": offmem_pad,
    }
