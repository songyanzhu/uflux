"""
UFLUX-DCM (Differentiable Carbon Model): a monthly carbon-cycle model whose parameters are set by neural networks
(configuration v15b).

UFLUX-DCM uses a DALEC2-type carbon-balance structure (Williams et al. 2005, Biogeosciences 2:1-20; Bloom & Williams
2015, Biogeosciences 12:1299-1315; Bloom et al. 2016, PNAS 113:1285-1290), re-implemented from the published
equations in PyTorch with additional processes listed below.

GPP is the forcing (observed at towers, or a GPP product such as UFLUX). The model adds carbon pools, turnover and
respiration, and returns Reco, Rh, NEE and the pools. K independent models (e.g. folds x seeds x forcings) are
trained in one batch: every tensor carries a leading model dimension K and every network layer is K independent
linear layers (torch.baddbmm).

Model (monthly steps, dt = days in the month; fluxes g C m-2 d-1, pools g C m-2)
-------------------------------------------------------------------------------
- Autotrophic respiration Ra = f_a * GPP (growth) + m_r * C_live * E_a (maintenance),
  C_live = foliage + root + s_w * wood.  NPP = (GPP - Ra) * dt.
  E_a = exp(theta_a * [(T_clim - 15) + (1 - acc) * (T - T_clim)])        thermal acclimation of maintenance respiration
        * <exp(-a_ra * D_w)>_month                                          daily drought index, averaged per month
        * [(1 - s_sub) + s_sub * clip(GPP / GPP_clim, 0, 2)]                substrate limitation
- Foliage carbon = LMA * LAI (LAI is prescribed). Leaf demand D = LMA * [max(0, dLAI) + LAI_{t-1} * k_fol * dt] is
  met first from the labile pool, then from NPP; leaf loss LMA * [max(0, -dLAI) + LAI_{t-1} * k_fol * dt] goes to
  litter.
- Remaining NPP is allocated to labile, root and wood (softmax f_lab, f_root, f_wood). An NPP deficit is taken from
  the labile pool first, then from wood (carbon is conserved). The labile pool is capped at LMA * LAI_max + 50;
  overflow goes to wood (woody types), export (crops 100 %, grass and cropland/natural mosaic 50 %) or litter.
- Root -> litter; wood -> soil organic matter (SOM), as in DALEC2.
- Decomposition rate = k * exp(theta * [(T_clim - 15) + (1 - acc_h) * (T - T_clim)]) * <exp(-a_rh * D_w)>_month.
  A fraction h of litter decomposition goes to SOM, the rest is heterotrophic respiration; SOM decomposition is all
  heterotrophic respiration.
- Reco = Ra + Rh; NEE = Reco - GPP.
- D_w (as in HybridFlux, uflux.hybridflux): D_w = (relu(x) / 0.3)^p, x = sum_c pi_c * (dryness_c - 0.5), with daily
  dryness channels (e.g. exponentially filtered soil-water anomalies scaled to the site range, 0.5 = normal),
  learned channel weights pi (softmax) and p = 1 + 2 sigmoid(z_p).
- Initial pools: steady state under the mean forcing of the first 60 months, times disequilibrium factors d_som and
  d_wood (optionally scaled by stand age for wood).

Parameters (network output -> sigmoid -> range; rates mapped in log space): see PARAM_RANGES.

Ecological and dynamical constraints (EDC; violation is 0 when satisfied): litter faster than SOM, root faster than
wood, leaves faster than wood, root:leaf carbon ratio within 0.2-5, CUE within 0.2-0.8, pool trends (first vs last
three years) within 1 %/yr, wood never negative. The squared violations are added to the loss (weight lambda).

Usage
-----
    from uflux.dcm import DCMForcing, DCM, train
    fc = DCMForcing(T_air, LAI, days, igbp, dry, day_month)          # see DCMForcing for shapes
    model = DCM(K, n_feat, fc)
    nee, reco, rh, edc, pools, params = model(features, gpp)           # features [K, S, F], gpp [K, S, T]
    model, history = train(model, features, gpp, obs_nee, obs_reco, train_mask, val_mask)

Requires numpy and PyTorch.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

__all__ = ["PARAM_RANGES", "DCMForcing", "BLinear", "DCM", "data_loss", "mean_loss", "edc_penalty", "DALECForcing", "DALECB",
           "clip_per_member", "train"]

# name: (lower, upper, log-scale)
PARAM_RANGES = {
    "fa": (0.10, 0.60, False),                                 # growth respiration fraction
    "m_r": (1e-5, 1e-2, True),                                 # maintenance respiration coefficient at 15 degC, d-1
    "theta_a": (0.02, 0.10, False),                            # temperature sensitivity of maintenance respiration
    "s_w": (0.005, 0.2, True),                                 # fraction of wood that respires (sapwood)
    "LMA": (20, 200, True),                                    # leaf mass per area, g C m-2
    "k_fol": (1 / (8 * 365), 1 / (0.5 * 365), True),           # basal leaf turnover, d-1
    "k_root": (1e-4, 1e-2, True),                              # root turnover, d-1
    "k_wood": (2.5e-5, 1e-3, True),                            # wood turnover, d-1
    "k_lit": (1e-4, 1e-2, True),                               # litter decomposition at 15 degC, d-1
    "k_som": (1e-6, 1e-3, True),                               # SOM decomposition at 15 degC, d-1
    "h": (0.05, 0.6, False),                                   # humified fraction of litter decomposition
    "theta": (0.02, 0.10, False),                              # temperature sensitivity of decomposition
    "d_som": (0.9, 1.1, False),                                # initial SOM relative to steady state
    "d_wood": (0.2, 2.0, False),                               # initial wood relative to steady state
    "acc": (0.0, 0.8, False),                                  # thermal acclimation of maintenance respiration
    "w_ra": (0.0, 1.0, False),                                 # drought down-regulation of Ra (f_W branch)
    "s_sub": (0.0, 1.0, False),                                # substrate (GPP) limitation of maintenance resp.
    "w_rh": (0.0, 1.0, False),                                 # drought strengthening of Rh (f_W branch)
    "a_rh": (0.0, 3.0, False),                                 # sensitivity of Rh to D_w
    "a_ra": (0.0, 3.0, False),                                 # sensitivity of maintenance respiration to D_w
}
NAMES = list(PARAM_RANGES)
N0 = 60                          # steady-state initial pools: mean forcing of the first 60 months
UMOL_GC = 12.011e-6 * 86400      # umol m-2 s-1 -> g C m-2 d-1
NEDGE = 36                       # pool change rates: mean of the first and last 36 months
WOODY = ("ENF", "EBF", "DNF", "DBF", "MF", "WSA", "SAV", "CSH", "OSH")


class DCMForcing:
    """Site x month forcing shared by all K models.

    T_air: [S, T] monthly mean air temperature (degC); T must be a multiple of 12 starting in January.
    LAI: [S, T] leaf area index (m2 m-2).
    days: [S, T] or [T] days in each month.
    igbp: [S] IGBP class strings.
    dry: [S, D, C] daily dryness channels (0.5 = normal; larger = drier).
    day_month: [D] month index (0..T-1) of each day in `dry`.
    soil_water: optional [S, T, 4] relative soil-water indices for the alternative monthly f_W branch
        (used only when dw_mode is "off" or "rh").
    months: optional [T] calendar month (1-12) of each step (default: Jan-Dec repeated).
    lai_scale: multiplicative LAI correction by IGBP class (default: DBF x 1.25, from GBOV ground LAI).
    age: optional [S] stand age (years) to scale initial wood: wood0 = steady state * (1 - exp(-k_wood * age)).
    disturbance: optional [S, T] fraction of wood removed by stand-replacing disturbance each month; a fraction
        `dist_emit` is emitted immediately, the rest goes to litter.
    """

    def __init__(self, T_air, LAI, days, igbp, dry, day_month, soil_water=None, months=None,
                 lai_scale=None, age=None, disturbance=None, dist_emit=0.5, device=None):
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        f32 = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)  # noqa: E731
        T_air = np.asarray(T_air, np.float32)
        S, T = T_air.shape
        if T % 12:
            raise ValueError("The number of months must be a multiple of 12, starting in January")
        self.S, self.T, self.device = S, T, dev
        igbp = np.asarray(igbp).astype(str)
        self.igbps = sorted(np.unique(igbp))
        self.igbp_idx = torch.tensor(pd_index(self.igbps, igbp), device=dev)
        scale = {"DBF": 1.25} if lai_scale is None else lai_scale
        lai = np.asarray(LAI, np.float32) * np.array([scale.get(g, 1.0) for g in igbp], np.float32)[:, None]
        days = np.broadcast_to(np.asarray(days, np.float32), (S, T))
        mo = np.tile(np.arange(1, 13), T // 12) if months is None else np.asarray(months)
        tclim = np.stack([T_air[:, mo == m].mean(1) for m in range(1, 13)], 1)[:, mo - 1]
        self.TT, self.LAI_T, self.DAYS, self.TCLIM = f32(T_air), f32(lai), f32(days), f32(tclim)
        self.LAIMAX = f32(lai.reshape(S, -1, 12).max(2).mean(1))       # multi-year mean of annual maximum LAI
        self.SMX = f32(np.zeros((S, T, 4)) if soil_water is None else soil_water)
        self.DRY = f32(dry)
        self.NCH = self.DRY.shape[-1]
        dm = np.asarray(day_month)
        A = np.zeros((len(dm), T), np.float32)
        A[np.arange(len(dm)), dm] = 1.0
        self.MAVG = f32(A / np.maximum(A.sum(0, keepdims=True), 1))      # [D, T] daily -> monthly mean
        self.OV_WOOD = f32(np.isin(igbp, WOODY))
        self.OV_EXP = f32(np.where(igbp == "CRO", 1.0, np.where(np.isin(igbp, ["GRA", "CVM"]), 0.5, 0.0)))
        self.OV_LIT = 1 - self.OV_WOOD - self.OV_EXP
        self.AGE0 = None if age is None else f32(age)
        self.DIST = None if disturbance is None else f32(disturbance)
        self.DIST_EMIT = dist_emit
        self.YEARS_SPAN = (T - NEDGE) / 12


def pd_index(vocab, values):
    lut = {k: i for i, k in enumerate(vocab)}
    return np.array([lut[v] for v in values])


class BLinear(nn.Module):
    """K independent linear layers: x [K, N, i] -> [K, N, o]."""
    def __init__(self, K, n_in, n_out, zero=False):
        super().__init__()
        bd = 1 / np.sqrt(n_in)
        self.w = nn.Parameter(torch.zeros(K, n_in, n_out) if zero else torch.empty(K, n_in, n_out).uniform_(-bd, bd))
        self.b = nn.Parameter(torch.zeros(K, 1, n_out) if zero else torch.empty(K, 1, n_out).uniform_(-bd, bd))

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


class DCM(nn.Module):
    """K differentiable UFLUX-DCM models in one batch. forward(feat [K, S, F], gpp [K, S, T]) returns
    nee, reco, rh [K, S, T]; edc (dict of [K, S] violations); pools [K, S, 5, T] (labile, root, wood, litter, SOM)
    if return_pools else None; and a dict of site parameters and diagnostics [K, S]."""

    def __init__(self, K, n_feat, forcing):
        super().__init__()
        self.K, self.fc = K, forcing
        self.net = nn.Sequential(BLinear(K, n_feat, 64), nn.Tanh(), BLinear(K, 64, 64), nn.Tanh(),
                                 BLinear(K, 64, len(NAMES) + 3, zero=True))      # starts at the middle of each range
        self.emb = nn.Parameter(torch.randn(K, len(forcing.igbps), 3))            # vegetation-type embedding (f_W)
        self.fw = nn.Sequential(BLinear(K, 7, 16), nn.Tanh(), BLinear(K, 16, 1))  # f_W(4 water indices, embedding)
        self.register_buffer("fw_mask", torch.ones(4))
        self.ra_fix = True                         # False: acc = w_ra = 0
        self.sub_fix, self.rh_fix = True, True     # False: s_sub = 0 / w_rh = 0
        self.z_dw = nn.Parameter(torch.zeros(K, forcing.NCH))                     # D_w channel weights (softmax)
        self.z_p = nn.Parameter(torch.full((K,), -1.0))                           # p = 1 + 2 sigmoid(z_p), ~1.5
        self.acc_h = 0.0                           # thermal acclimation of Rh (0 in training)
        self.dw_mode = "both"                      # where D_w acts: "both" (Rh + Ra), "rh" (Rh only), "off"

    def params(self, feat):                        # feat [K, S, F] -> each parameter [K, S]
        raw = self.net(feat)
        p = {}
        for k, name in enumerate(NAMES):
            lo, hi, lg = PARAM_RANGES[name]
            s = torch.sigmoid(raw[..., k])
            p[name] = torch.exp(np.log(lo) + s * (np.log(hi) - np.log(lo))) if lg else lo + s * (hi - lo)
        alloc = torch.softmax(raw[..., -3:], -1)
        p["f_lab"], p["f_root"], p["f_wood"] = alloc[..., 0], alloc[..., 1], alloc[..., 2]
        return p

    def f_w(self):                                 # monthly water response [K, S, T] (alternative branch)
        K, S, T = self.K, self.fc.S, self.fc.T
        e = self.emb[:, self.fc.igbp_idx]                                             # [K, S, 3]
        h = torch.cat([self.fc.SMX[None].expand(K, -1, -1, -1) * self.fw_mask, e[:, :, None, :].expand(-1, -1, T, -1)], -1)
        return torch.sigmoid(self.fw(h.reshape(K, S * T, 7)).reshape(K, S, T) + 2.0)

    def dw_month(self, a):                         # a [K, S] -> monthly mean of exp(-a D_w) [K, S, T]
        pi = torch.softmax(self.z_dw, -1)                                         # [K, C]
        x = torch.einsum("sdc,kc->ksd", self.fc.DRY - 0.5, pi)                    # [K, S, D]
        p = 1 + 2 * torch.sigmoid(self.z_p)[:, None, None]
        dw = (Fn.relu(x) / 0.3).clamp_min(1e-6) ** p
        return torch.exp(-a[..., None] * dw) @ self.fc.MAVG

    def forward(self, feat, gpp, return_pools=False):
        fc = self.fc
        S, T = fc.S, fc.T
        sq = self.params(feat)                                   # [K, S]
        p = {k: v[..., None] for k, v in sq.items()}             # [K, S, 1]
        g, K = gpp, gpp.shape[0]                                 # [K, S, T]
        tt, lai, days = fc.TT[None], fc.LAI_T[None], fc.DAYS[None]   # [1, S, T]
        if not self.ra_fix:
            for k in ("acc", "w_ra"):
                sq[k] = torch.zeros_like(sq[k])
                p[k] = sq[k][..., None]
        for flag, k in ((self.sub_fix, "s_sub"), (self.rh_fix, "w_rh")):
            if not flag:
                sq[k] = torch.zeros_like(sq[k])
                p[k] = sq[k][..., None]
        fw = self.f_w()
        if self.dw_mode == "off":
            E = torch.exp(p["theta"] * ((fc.TCLIM[None] - 15.0) + (1 - self.acc_h) * (tt - fc.TCLIM[None]))) * fw ** (1 + 2 * p["w_rh"])
        else:
            E = torch.exp(p["theta"] * ((fc.TCLIM[None] - 15.0) + (1 - self.acc_h) * (tt - fc.TCLIM[None]))) * self.dw_month(sq["a_rh"])
        tc = fc.TCLIM[None]
        Ea = torch.exp(p["theta_a"] * ((tc - 15.0) + (1 - p["acc"]) * (tt - tc))) * (self.dw_month(sq["a_ra"]) if self.dw_mode == "both" else fw ** p["w_ra"])
        gclim = g.reshape(K, S, -1, 12).mean(2).repeat(1, 1, T // 12)              # same-month multi-year mean
        Ea = Ea * ((1 - p["s_sub"]) + p["s_sub"] * (g / gclim.clamp_min(0.1)).clamp(0, 2))
        lai_prev = torch.cat([lai[..., :1], lai[..., :-1]], -1)
        dlai = lai - lai_prev
        leaf_turn = lai_prev * p["k_fol"] * days                 # LAI units per month
        # steady-state initial pools
        lit_leaf_rate = (p["LMA"] * (Fn.relu(-dlai) + leaf_turn) / days)[..., :N0].mean(-1, keepdim=True)
        dem_rate = (p["LMA"] * (Fn.relu(dlai) + leaf_turn) / days)[..., :N0].mean(-1, keepdim=True)
        Ea0 = Ea[..., :N0].mean(-1, keepdim=True)
        fol0 = p["LMA"] * lai[..., :N0].mean(-1, keepdim=True)
        num = (1 - p["fa"]) * g[..., :N0].mean(-1, keepdim=True) - dem_rate - p["m_r"] * Ea0 * fol0
        den = 1 + p["m_r"] * Ea0 * (p["f_root"] / p["k_root"] + p["s_w"] * p["d_wood"] * p["f_wood"] / p["k_wood"])
        npp_rem = Fn.relu(num) / den
        E0 = E[..., :N0].mean(-1, keepdim=True)
        c_lab = p["f_lab"] * npp_rem * 120
        c_root = p["f_root"] * npp_rem / p["k_root"]
        c_wood = p["d_wood"] * p["f_wood"] * npp_rem / p["k_wood"]
        c_lit = (lit_leaf_rate + p["f_root"] * npp_rem) / (p["k_lit"] * E0)
        c_som = p["d_som"] * (p["h"] * p["k_lit"] * E0 * c_lit + p["k_wood"] * c_wood) / (p["k_som"] * E0)
        c_lab, c_root, c_wood, c_lit, c_som = (x.squeeze(-1) for x in (c_lab, c_root, c_wood, c_lit, c_som))
        if fc.AGE0 is not None:                                  # stand age a: wood = steady state * (1 - e^(-k_wood a))
            c_wood = c_wood * (1 - torch.exp(-sq["k_wood"] * 365.25 * fc.AGE0[None]))
        lab_max = sq["LMA"] * fc.LAIMAX[None] + 50.0                      # labile pool cap
        c_lab = torch.minimum(c_lab, lab_max)
        out_rh, out_ra, out_rr, pools, out_ex = [], [], [], [], []
        out_ds = []
        acc = {k: 0.0 for k in ("leaf_lit", "root_lit", "npp_root", "npp_ag", "c_root", "c_lit", "c_som")}
        first = torch.zeros(K, S, 4, device=g.device)            # root, wood, litter, SOM: sums over first/last 36 months
        last = torch.zeros(K, S, 4, device=g.device)
        wood_min, npp_sum, gpp_sum, root_sum = c_wood, 0.0, 0.0, 0.0
        wood_sum = 0.0
        for t in range(T):
            dt = days[..., t]
            D = sq["LMA"] * (Fn.relu(dlai[..., t]) + leaf_turn[..., t])
            leaf_lit = sq["LMA"] * (Fn.relu(-dlai[..., t]) + leaf_turn[..., t])
            c_live = sq["LMA"] * lai[..., t] + c_root + sq["s_w"] * c_wood
            ra = sq["fa"] * g[..., t] + sq["m_r"] * c_live * Ea[..., t]          # growth + maintenance (per day)
            npp = (g[..., t] - ra) * dt
            s_lab = torch.minimum(D, c_lab)
            rem = npp - (D - s_lab)
            npp_r, deficit = Fn.relu(rem), Fn.relu(-rem)
            c_lab = c_lab - s_lab
            from_lab = torch.minimum(deficit, c_lab)                            # deficit taken from labile first
            c_lab = c_lab - from_lab + sq["f_lab"] * npp_r
            over = Fn.relu(c_lab - lab_max)                                     # labile overflow
            c_lab = c_lab - over
            out_ex.append(over * fc.OV_EXP / dt)
            deficit = deficit - from_lab
            root_lit = c_root * (1 - torch.exp(-sq["k_root"] * dt))
            c_root = c_root + sq["f_root"] * npp_r - root_lit
            wood_out = c_wood * (1 - torch.exp(-sq["k_wood"] * dt))
            c_wood = c_wood + sq["f_wood"] * npp_r - wood_out - deficit + over * fc.OV_WOOD
            if fc.DIST is not None:                              # disturbance: wood removed, part emitted, rest to litter
                dl = Fn.relu(c_wood) * fc.DIST[..., t]
                c_wood = c_wood - dl
                c_lit = c_lit + (1 - fc.DIST_EMIT) * dl
                out_ds.append(fc.DIST_EMIT * dl / dt)
            dec_lit = c_lit * (1 - torch.exp(-sq["k_lit"] * E[..., t] * dt))
            c_lit = c_lit + leaf_lit + root_lit - dec_lit + over * fc.OV_LIT
            dec_som = c_som * (1 - torch.exp(-sq["k_som"] * E[..., t] * dt))
            c_som = c_som + sq["h"] * dec_lit + wood_out - dec_som
            out_rh.append(((1 - sq["h"]) * dec_lit + dec_som) / dt)
            out_ra.append(ra)
            acc["leaf_lit"] = acc["leaf_lit"] + leaf_lit
            acc["root_lit"] = acc["root_lit"] + root_lit
            acc["npp_root"] = acc["npp_root"] + sq["f_root"] * npp_r
            acc["npp_ag"] = acc["npp_ag"] + D + sq["f_wood"] * npp_r
            acc["c_root"], acc["c_lit"], acc["c_som"] = acc["c_root"] + c_root, acc["c_lit"] + c_lit, acc["c_som"] + c_som
            out_rr.append(sq["m_r"] * c_root * Ea[..., t] + sq["fa"] * g[..., t] * sq["f_root"])   # root respiration
            pv = torch.stack([c_root, c_wood, c_lit, c_som], -1)
            if t < NEDGE:
                first = first + pv
            if t >= T - NEDGE:
                last = last + pv
            wood_min = torch.minimum(wood_min, c_wood)
            wood_sum = wood_sum + c_wood
            npp_sum, gpp_sum, root_sum = npp_sum + npp, gpp_sum + g[..., t] * dt, root_sum + c_root
            if return_pools:
                pools.append(torch.stack([c_lab, c_root, c_wood, c_lit, c_som], -1))
        rh = torch.stack(out_rh, -1)
        self.last_export = torch.stack(out_ex, -1)                  # harvest / grazing export, g C m-2 d-1
        self.last_dist = torch.stack(out_ds, -1) if out_ds else None   # disturbance emission, g C m-2 d-1
        reco = torch.stack(out_ra, -1) + rh
        nee = reco - g
        # EDC violations (0 when satisfied), [K, S]
        cue = npp_sum / gpp_sum.clamp_min(1e-6)
        fol_mean = sq["LMA"] * fc.LAI_T.mean(1)[None]
        rate = torch.abs(torch.log(last.clamp_min(1e-3) / first.clamp_min(1e-3))) / fc.YEARS_SPAN
        edc = {
            "lit_faster_som": Fn.relu(torch.log(sq["k_som"] / sq["k_lit"])),
            "root_faster_wood": Fn.relu(torch.log(sq["k_wood"] / sq["k_root"])),
            "leaf_faster_wood": Fn.relu(torch.log(sq["k_wood"] / sq["k_fol"])),
            "root_leaf_ratio": Fn.relu(torch.abs(torch.log((root_sum / T).clamp_min(1e-3) / fol_mean)) - np.log(5)),
            "cue_range": 5 * (Fn.relu(0.2 - cue) + Fn.relu(cue - 0.8)),
            "pool_trend": (Fn.relu(rate - 0.01) / 0.01).sum(-1),
            "wood_nonneg": Fn.relu(-wood_min) / (first[..., 1] / NEDGE + 100),
        }
        sq["CUE_total"] = cue
        rr = torch.stack(out_rr, -1)
        self.last_rroot = rr
        sq["Rh_ann"] = rh.mean(-1) * 365.25
        sq["Rroot_ann"] = rr.mean(-1) * 365.25
        sq["Rs_ann"] = sq["Rh_ann"] + sq["Rroot_ann"]
        yrs = T / 12
        sq["Litterfall_ann"], sq["Rootlit_ann"] = acc["leaf_lit"] / yrs, acc["root_lit"] / yrs
        sq["NPProot_ann"], sq["ANPP_ann"] = acc["npp_root"] / yrs, acc["npp_ag"] / yrs
        sq["TBCA_ann"] = sq["NPProot_ann"] + sq["Rroot_ann"]
        sq["C_root_mean"], sq["C_lit_mean"], sq["C_som_mean"] = acc["c_root"] / T, acc["c_lit"] / T, acc["c_som"] / T
        sq["leaf_rd25"] = sq["m_r"] * torch.exp(10 * sq["theta_a"]) * sq["LMA"] / UMOL_GC
        sq["C_wood_mean"] = wood_sum / T
        sq["C_fol_peak"] = sq["LMA"] * fc.LAIMAX[None]
        sq["C_ag_mean"] = 0.8 * sq["C_wood_mean"] + sq["C_fol_peak"]
        pools = torch.stack(pools, -1) if return_pools else None      # [K, S, 5, T]
        return nee, reco, rh, edc, pools, sq


# ---------------------------------------------------------------- training
def data_loss(nee, reco, obs_nee, obs_reco, w, var_nee, var_reco):
    """Variance-normalised MSE of NEE and Reco on weighted site-months, one value per model [K]."""
    n = w.sum((1, 2)).clamp_min(1)
    return (((nee - obs_nee) ** 2 * w).sum((1, 2)) / n / var_nee
            + ((reco - obs_reco) ** 2 * w).sum((1, 2)) / n / var_reco)


def mean_loss(nee, obs_nee, w, var_site_mean):
    """Error of the site-mean NEE (across-site skill), one value per model [K]."""
    n_m = w.sum(2)
    err = ((nee - obs_nee) * w).sum(2) / n_m.clamp_min(1)
    has = (n_m > 0).float()
    return (err ** 2 * has).sum(1) / has.sum(1).clamp_min(1) / var_site_mean


def edc_penalty(edc):
    """Mean squared EDC violation over all sites, [K]."""
    return sum((v ** 2).mean(1) for v in edc.values())


def clip_per_member(model, max_norm=5.0):
    """Gradient-norm clipping separately for each of the K models."""
    ps = [q for q in model.parameters() if q.grad is not None]
    tot = sum(q.grad.pow(2).reshape(q.shape[0], -1).sum(1) for q in ps)
    scale = (max_norm / (tot.sqrt() + 1e-6)).clamp(max=1.0)
    for q in ps:
        q.grad.mul_(scale.view(-1, *([1] * (q.dim() - 1))))


def train(model, feat, gpp, obs_nee, obs_reco, train_mask, val_mask, lam=1.0, w_mean=1.0, extra_loss=None,
          lr=5e-3, weight_decay=0.0, max_epochs=3000, patience=50, verbose=True):
    """Train K models in one batch with per-model early stopping.

    feat [K, S, F]; gpp [K, S, T]; obs_nee, obs_reco [S, T] (NaN where missing);
    train_mask, val_mask [K, S, T] boolean (site-months used for training / early stopping of each model).
    extra_loss: optional callable(model, rh, params, train_mask) -> [K] added to the training loss
        (e.g. biomass, soil-carbon or respiration constraints).
    The validation loss is checked every 10 epochs; a model stops after `patience` checks without improvement
    and keeps its best weights. Returns (model, history list).
    """
    dev = gpp.device
    valid = torch.isfinite(obs_nee) & torch.isfinite(obs_reco)
    o_nee, o_reco = torch.nan_to_num(obs_nee), torch.nan_to_num(obs_reco)
    var_nee, var_reco = float(np.nanvar(obs_nee.cpu().numpy())), float(np.nanvar(obs_reco.cpu().numpy()))
    var_sm = float(np.nanvar(np.nanmean(obs_nee.cpu().numpy(), 1)))
    w_tr = (train_mask & valid[None]).float()
    w_va = (val_mask & valid[None]).float()
    site_tr = train_mask.any(-1)
    K = gpp.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best = torch.full((K,), 1e9, device=dev)
    bad = torch.zeros(K, dtype=torch.long, device=dev)
    active = torch.ones(K, dtype=torch.bool, device=dev)
    best_state = {n: q.detach().clone() for n, q in model.named_parameters()}
    hist = []
    for ep in range(max_epochs):
        opt.zero_grad()
        nee, reco, rh, edc, _, sqk = model(feat, gpp)
        ltr = data_loss(nee, reco, o_nee, o_reco, w_tr, var_nee, var_reco) + w_mean * mean_loss(nee, o_nee, w_tr, var_sm)
        if extra_loss is not None:
            ltr = ltr + extra_loss(model, rh, sqk, site_tr)
        pen = edc_penalty(edc)
        (ltr + lam * pen).sum().backward()
        if ep % 10 == 0:                                   # early stopping on the pre-update weights
            with torch.no_grad():
                lva = data_loss(nee, reco, o_nee, o_reco, w_va, var_nee, var_reco) + w_mean * mean_loss(nee, o_nee, w_va, var_sm)
                imp = (lva < best - 1e-4) & active
                best = torch.where(imp, lva, best)
                bad = torch.where(imp, torch.zeros_like(bad), bad + 1)
                for n, q in model.named_parameters():
                    best_state[n][imp] = q.detach()[imp]
                active = active & ~(bad >= patience)
            hist.append(dict(epoch=ep, train=ltr.mean().item(), val=lva.mean().item(), edc=pen.mean().item(),
                             active=int(active.sum())))
            if verbose and ep % 200 == 0:
                print(f"epoch {ep}: train {ltr.mean().item():.3f}, val {lva.mean().item():.3f}, "
                      f"EDC {pen.mean().item():.4f}, active {int(active.sum())}/{K}", flush=True)
            if not active.any():
                break
        clip_per_member(model)
        for q in model.parameters():
            if q.grad is not None:
                q.grad[~active] = 0
        opt.step()
        with torch.no_grad():                              # stopped models keep their best weights
            for n, q in model.named_parameters():
                q[~active] = best_state[n][~active]
    with torch.no_grad():
        for n, q in model.named_parameters():
            q.copy_(best_state[n])
    return model, hist


# Backward-compatible aliases (pre-rename names)
DALECForcing = DCMForcing
DALECB = DCM
