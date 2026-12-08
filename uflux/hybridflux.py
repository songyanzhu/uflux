"""
HybridFlux v2.3: a physics-guided hybrid model of GPP, ecosystem respiration (Reco), NEE and latent heat (LE).

Neural networks set the parameters of an explicit physiological structure. Site parameters come from a context
network fed with site attributes (not site IDs) and are bounded to physical ranges; response shapes and memory time
scales are learned from eddy-covariance data.

Model structure
---------------
GPP  = eps * APAR * f_T * f_VPD * f_W * f_heat * f_cold      (linear light-use efficiency; light saturation is not
                                                              identifiable at daily scale)
       APAR   = PAR * fAPAR,  fAPAR = clip(EVI2 / 0.8, 0, 1.25)
       f_T    : asymmetric single peak; the optimum acclimates to the past 30 days:
                T_opt = T_opt0 + b_acc * (T30 - site mean air temperature)
       f_VPD  = exp(-a_v * (1 + b_v * D_w) * h_v(VPD)),  h_v monotonic increasing, h_v(0) = 0;
                drier soil makes GPP more sensitive to VPD
       f_W    = exp(-a_w * D_w)
       f_heat = exp(-a_h * H / 5),  H = exponential filter of max(0, Tmax - T_crit) (heat legacy, learned time scale)
       f_cold = sigmoid((S - S_c) / r_S) * sigmoid((T_soil - T_soil,c) / r_soil) * (1 - c_snow * snow cover)
                S = exponential filter of air temperature (cold-acclimation state, after Makela et al. 2004)
D_w  = (relu(x) / 0.3)^p,  x = sum_c pi_c * (dryness_c - 0.5),  pi = softmax (learned weights of water channel x
       time scale). dryness = 1 - exponentially filtered relative wetness. Each water channel and the water balance
       P - PET are scaled to the 5th-95th percentile range of each site. The reference 0.5 is "normal": only days
       drier than normal are stressed; D_w = 1 is about 0.3 drier than normal (roughly below the site's 20th
       percentile). p in (1, 3): stress grows faster as soil dries. a_w has a lower bound (0.05) and a small initial
       value (0.3).
       Water-channel memory is at least 3 days (T_MIN_WATER), so that same-day P - PET cannot act as a
       "did it rain today" weather signal.
Reco = (R0 + k_g * GPP) * f_T,R(lambda * T_air + (1 - lambda) * T_soil) * exp(-a_wR * D_w)
       f_T,R = Lloyd-Taylor increase x high-temperature decline (1 at 15 degC)
NEE  = Reco - GPP
LE   = Penman-Monteith: (Delta * Rn + rho c_p * VPD * g_a) / (Delta + gamma * (1 + g_a / g_c))
       g_c = g0 + k_gc * GPP / sqrt(VPD)   (Medlyn-type: canopy conductance coupled to photosynthesis, so water
                                             stress lowers ET through GPP)
       g_a = c_a * wind speed
       Training on observed LE lets stomatal closure constrain the water-stress parameters directly.
Loss: MSE of each target divided by that target's variance, then weighted (GPP, NEE, Reco and LE have different units).

Changes from v2.2: the water reference point was the site 95th percentile, so almost every day counted as dry; the
initial model suppressed GPP everywhere, a_w went to 0 and the water response received no gradient. v2.3 uses the
"normal" reference, a fixed scale and a lower bound on the sensitivity.

Usage
-----
    from uflux.hybridflux import HybridFlux
    m = HybridFlux(device="cuda").fit(X_train, y_train)
    m.predict(X_test)                      # DataFrame[GPP, Reco, NEE, LE]; components=True adds each factor
    m.site_params(); m.global_params(); m.curves()

X: DataFrame with a MultiIndex (site, date) and the columns in HybridFlux.COLS (required: shortwave radiation, air
temperature, VPD, precipitation, EVI2, IGBP class) plus the water channels in `water_cols`.
y: same index; any of NEE, GPP_NT, GPP_DT, Reco_NT, Reco_DT, LE_obs (whichever are present are used).
Units: radiation W m-2, temperature degC, VPD hPa, precipitation mm d-1, fluxes g C m-2 d-1, LE W m-2.

Requires numpy, pandas and PyTorch.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["HybridFlux", "MonoNet", "ema_conv", "makkink_pet"]


class MonoNet(nn.Module):
    """Monotonically increasing in all inputs: non-negative weights + tanh."""
    def __init__(self, n_in, hidden=16):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(n_in, hidden) * 0.3)
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.W2 = nn.Parameter(torch.randn(hidden, 1) * 0.3)
        self.b2 = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        h = torch.tanh(x @ F.softplus(self.W1) + self.b1)
        return (h @ F.softplus(self.W2) + self.b2).squeeze(-1)


def ema_conv(x, logT, dt=1.0):
    """x: [S, T] continuous series -> [S, K, T]: causal exponential filters with K time constants;
    alpha = 1 - exp(-dt / T)."""
    Tk = torch.exp(logT)
    L = int(np.clip(4 * Tk.max().item() / dt, 8, 400))
    L = min(L, x.shape[1])
    a = 1 - torch.exp(-dt / Tk)
    lag = torch.arange(L, device=x.device, dtype=x.dtype)
    w = a[:, None] * (1 - a[:, None]) ** lag[None, :]
    w = torch.flip(w / w.sum(1, keepdim=True), dims=[1])[:, None, :]
    xp = F.pad(x[:, None, :], (L - 1, 0), mode="replicate")
    return F.conv1d(xp, w)


def makkink_pet(t_c, sw_w_m2):
    """Makkink potential evapotranspiration (mm d-1) from air temperature (degC) and shortwave radiation (W m-2)."""
    es = 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))
    delta = 4098 * es / (t_c + 237.3) ** 2
    return np.maximum(0.61 * delta / (delta + 0.066) * (sw_w_m2 * 0.0864) / 2.45 - 0.12, 0)


class _HybridNet(nn.Module):
    # Site parameters: name -> (lower, upper[, initial]); a context-network output of 0 gives the midpoint
    # (or the initial value, if given).
    PARAMS = {
        "eps": (0.2, 5.0),        # g C MJ-1 APAR, unstressed light-use efficiency
        "Topt0": (10.0, 35.0), "w_lo": (5.0, 25.0), "w_hi": (3.0, 15.0),
        "a_v": (0.0, 3.0), "b_v": (0.0, 2.0, 0.3), "a_w": (0.05, 2.0, 0.3),
        "S_c": (-10.0, 10.0), "Tsoil_c": (-5.0, 5.0),
        "T_crit": (25.0, 40.0), "a_h": (0.0, 1.0),
        "R0": (0.0, 6.0), "k_g": (0.0, 1.0), "E0": (50.0, 450.0),
        "T_hiR": (18.0, 40.0), "w_hiR": (1.0, 8.0), "a_wR": (0.0, 2.0, 0.1),
        "k_gc": (0.05, 4.0),      # mm s-1 per (g C m-2 d-1 * kPa^-0.5)
        "g0": (0.0, 5.0),         # mm s-1, conductance unrelated to photosynthesis (soil evaporation, interception)
        "c_a": (0.002, 0.05),     # g_a = c_a * wind speed (m s-1)
    }
    E_REF = 0.8
    T_MIN_WATER = 3.0             # lower bound of water-channel memory (days): no single-day weather signal
    RHO_CP = 1.2 * 1013.0         # J m-3 K-1
    GAMMA = 0.066                 # kPa K-1

    def __init__(self, n_igbp, n_kg, n_num, n_water, K=3, hidden=16, dropout=0.2):
        super().__init__()
        self.K, self.n_water = K, n_water
        self.emb_igbp = nn.Embedding(n_igbp, 4)
        self.emb_kg = nn.Embedding(n_kg, 4)
        self.ctx = nn.Sequential(nn.Linear(8 + n_num, hidden), nn.Tanh(), nn.Dropout(dropout),
                                 nn.Linear(hidden, len(self.PARAMS)))
        nn.init.zeros_(self.ctx[-1].weight)
        with torch.no_grad():                         # parameters with an initial value: bias so sigmoid hits it
            b = torch.zeros(len(self.PARAMS))
            for i, v in enumerate(self.PARAMS.values()):
                if len(v) == 3:
                    f = (v[2] - v[0]) / (v[1] - v[0])
                    b[i] = float(np.log(f / (1 - f)))
            self.ctx[-1].bias.copy_(b)
        self.h_v = MonoNet(1)
        self.z_wch = nn.Parameter(torch.zeros((n_water + 1) * K))     # water channel x time-scale weights (softmax)
        self.z_p = nn.Parameter(torch.tensor(-1.0))                     # shape exponent p = 1 + 2 sigmoid(z_p), ~1.5
        T0 = torch.tensor([5.0, 20.0, 60.0][:K])
        self.logT_w = nn.Parameter(torch.log(T0).repeat(n_water, 1))           # [n_water, K]
        self.logT_wb = nn.Parameter(torch.log(torch.tensor([15.0, 45.0, 90.0][:K])))
        self.logT_S = nn.Parameter(torch.log(torch.tensor([5.0])))             # cold-acclimation state
        self.logT_H = nn.Parameter(torch.log(torch.tensor([7.0])))             # heat legacy
        self.z_acc = nn.Parameter(torch.tensor(0.0))     # heat-acclimation slope b_acc in (0, 1)
        self.z_rS = nn.Parameter(torch.tensor(0.0))      # width of the cold-limitation ramp
        self.z_rs = nn.Parameter(torch.tensor(0.0))      # width of the soil-temperature ramp
        self.z_snow = nn.Parameter(torch.tensor(0.0))    # snow reduction coefficient
        self.z_lam = nn.Parameter(torch.tensor(0.0))     # weight of air temperature in the respiration temperature

    def ctx_parameters(self):
        return list(self.emb_igbp.parameters()) + list(self.emb_kg.parameters()) + list(self.ctx.parameters())

    def context(self, C):
        z = torch.cat([self.emb_igbp(C["igbp"]), self.emb_kg(C["kg"]), C["num"]], dim=1)
        o = self.ctx(z)
        return {k: v[0] + (v[1] - v[0]) * torch.sigmoid(o[:, i]) for i, (k, v) in enumerate(self.PARAMS.items())}

    def globals_(self):
        return {"b_acc": torch.sigmoid(self.z_acc), "ramp_S": 0.5 + 4.5 * torch.sigmoid(self.z_rS),
                "ramp_Tsoil": 0.5 + 4.5 * torch.sigmoid(self.z_rs), "snow_coef": torch.sigmoid(self.z_snow),
                "lambda_air": torch.sigmoid(self.z_lam)}

    def logT_eff(self, logT):
        """Effective time constant = T_MIN_WATER + exp(logT)."""
        return torch.log(self.T_MIN_WATER + torch.exp(logT))

    def water_weights(self):
        return torch.softmax(self.z_wch, 0)

    def water_stress(self, dry):
        """dry: [..., C], C = (n_water + 1) * K; 0.5 = normal."""
        x = (dry - 0.5) @ self.water_weights()
        p = 1 + 2 * torch.sigmoid(self.z_p)
        return (F.relu(x) / 0.3).clamp(min=1e-6) ** p

    @staticmethod
    def f_temp(T, Topt, w_lo, w_hi):
        d = T - Topt
        return torch.exp(-(d / torch.where(d < 0, w_lo, w_hi)) ** 2)

    @staticmethod
    def f_resp_temp(T, E0, T_hi, w_hi):
        T = T.clamp(min=-40.0)
        lt = torch.exp(E0 * (1 / 61.02 - 1 / (T + 46.02)))
        dec = torch.sigmoid(-(T - T_hi) / w_hi) / torch.sigmoid(-(15.0 - T_hi) / w_hi)
        return lt * dec

    def forward(self, Pd, C, dt=1.0):
        c = {k: v[:, None] for k, v in self.context(C).items()}
        g = self.globals_()
        # ---- water memory -> stress index D_w
        mem = [ema_conv(Pd["W"][:, j], self.logT_eff(self.logT_w[j]), dt) for j in range(self.n_water)]  # [S, K, T]
        mwb = ema_conv(Pd["WB"], self.logT_eff(self.logT_wb), dt)                                       # site-scaled
        dry = torch.cat([1 - m for m in mem] + [1 - mwb], 1).permute(0, 2, 1)              # [S, T, (n_water+1)K]
        Dw = self.water_stress(dry)
        # ---- temperature memory: heat acclimation (30 d), cold-acclimation state S, heat accumulation H
        T = Pd["T"]
        T30 = ema_conv(T, torch.log(torch.tensor([30.0], device=T.device)), dt)[:, 0]
        S = ema_conv(T, self.logT_S, dt)[:, 0]
        H = ema_conv(F.relu(Pd["Tmax"] - c["T_crit"]), self.logT_H, dt)[:, 0]
        Topt = (c["Topt0"] + g["b_acc"] * (T30 - C["T_mean_raw"][:, None])).clamp(5.0, 40.0)
        # ---- GPP
        fA = (Pd["EVI2"] / self.E_REF).clamp(0.0, 1.25)
        apar = Pd["PAR"] * fA
        fT = self.f_temp(T, Topt, c["w_lo"], c["w_hi"])
        hv = self.h_v((Pd["VPD"] / 10.0)[..., None]) - self.h_v(torch.zeros(1, 1, device=T.device))
        fV = torch.exp(-c["a_v"] * (1 + c["b_v"] * Dw) * hv)
        fW = torch.exp(-c["a_w"] * Dw)
        fH = torch.exp(-c["a_h"] * H / 5.0)
        fC = (torch.sigmoid((S - c["S_c"]) / g["ramp_S"])
              * torch.sigmoid((Pd["Tsoil"] - c["Tsoil_c"]) / g["ramp_Tsoil"])
              * (1 - g["snow_coef"] * Pd["snow"]))
        gpp = c["eps"] * apar * fT * fV * fW * fH * fC
        # ---- Reco
        TR = g["lambda_air"] * T + (1 - g["lambda_air"]) * Pd["Tsoil"]
        fTR = self.f_resp_temp(TR, c["E0"], c["T_hiR"], c["w_hiR"])
        fWR = torch.exp(-c["a_wR"] * Dw)
        reco = (c["R0"] + c["k_g"] * gpp) * fTR * fWR
        # ---- LE: Penman-Monteith with canopy conductance coupled to GPP
        vpd_kpa = (Pd["VPD"] / 10.0).clamp(min=0.05)
        gc = (c["g0"] + c["k_gc"] * gpp / torch.sqrt(vpd_kpa)) / 1000.0 + 1e-5       # m s-1
        ga = c["c_a"] * Pd["wind"].clamp(min=0.5)                                       # m s-1
        es = 0.6108 * torch.exp(17.27 * T / (T + 237.3))
        delta = 4098 * es / (T + 237.3) ** 2                                            # kPa K-1
        le = (delta * Pd["Rn"] + self.RHO_CP * vpd_kpa * ga) / (delta + self.GAMMA * (1 + ga / gc))
        return {"GPP": gpp, "Reco": reco, "NEE": reco - gpp, "LE": le,
                "APAR": apar, "fAPAR": fA, "f_T": fT, "Topt": Topt.expand_as(T), "f_VPD": fV, "f_W": fW,
                "f_heat": fH, "f_cold": fC, "D_w": Dw, "f_T_R": fTR, "f_W_R": fWR,
                "g_c_mm_s": gc * 1000.0, "H_heat": H, "S_cold": S}


class HybridFlux:
    """Physics-guided hybrid model of GPP, Reco, NEE and LE (see module docstring)."""
    COLS = dict(sw="shortwave_radiation_W_m2", ta="temperature_2m_C", tmax="temperature_2m_max_C",
                tsoil="soil_temperature_level_1_C", vpd="VPD_hPa", prec="precipitation_mm_day",
                evi="EVI2", snow="snow_cover_percent", nsw="net_shortwave_radiation_W_m2",
                nlw="net_thermal_radiation_W_m2", rn="Rn_fao", wind="wind_speed_m_s",
                igbp="IGBP_code", koppen="KOPPEN_code", dem="DEM_m", lat="latitude")
    REQUIRED = ("sw", "ta", "vpd", "prec", "evi", "igbp")
    TARGETS = {"NEE": ["NEE"], "GPP": ["GPP_NT", "GPP_DT"], "Reco": ["Reco_NT", "Reco_DT"], "LE": ["LE_obs"]}
    NUM_STATIC = ["DEM", "abs_lat", "T_mean", "P_mean", "PET_mean", "aridity", "VPD_mean", "PAR_mean",
                  "EVI2_mean", "EVI2_p95", "EVI2_amp"]

    def __init__(self, cols=None, water_cols=("SMrz_0_100cm", "GLEAM_S", "SMrz_anom", "GLEAM_S_anom"),
                 static_extra=(), device=None, K=3, hidden=16, dropout=0.2, weight_decay=1e-3, lr=5e-3,
                 max_epochs=3000, eval_every=20, patience=15, val_frac=0.15, weights=None, n_models=1, seed=0,
                 freq="D", verbose=True):
        """
        cols: overrides of the column names in COLS.
        water_cols: water channels (e.g. root-zone soil moisture, GLEAM S and their seasonal anomalies); each is
            scaled to the 5th-95th percentile range of its site.
        static_extra: extra static site attributes for the context network.
        weights: loss weights per target (default GPP 1, NEE 1, Reco 0.5, LE 0.5).
        n_models: ensemble size (each member has its own random validation sites for early stopping).
        freq: time step of X ("D" for daily, e.g. "7D" for weekly).
        """
        self.cols = {**self.COLS, **(cols or {})}
        self.water_cols, self.static_extra = list(water_cols), list(static_extra)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.K, self.hidden, self.dropout, self.weight_decay, self.lr = K, hidden, dropout, weight_decay, lr
        self.max_epochs, self.eval_every, self.patience, self.val_frac = max_epochs, eval_every, patience, val_frac
        self.weights = {"GPP": 1.0, "NEE": 1.0, "Reco": 0.5, "LE": 0.5, **(weights or {})}
        self.n_models, self.seed, self.freq, self.verbose = n_models, seed, freq, verbose
        self.dt = float(pd.Timedelta(freq if freq[0].isdigit() else "1" + freq).days or 1)

    # ------------------------------------------------------------ data -> site x time panel
    @staticmethod
    def _fill(w):
        w = w.interpolate(axis=1, limit_direction="both")
        w = w.T.fillna(w.mean(axis=1)).T
        a = w.to_numpy(np.float64)
        return np.nan_to_num(a, nan=np.nanmean(a) if np.isfinite(a).any() else 0.0)

    @staticmethod
    def _rel(w):
        """Scale to the 5th-95th percentile range of each site (on a grid: each pixel's own time series)."""
        q05, q95 = w.quantile(0.05, axis=1), w.quantile(0.95, axis=1)
        return w.sub(q05, axis=0).div((q95 - q05).replace(0, np.nan), axis=0).clip(-0.2, 1.2)

    def _panel(self, X, y=None):
        c, have = self.cols, (lambda k: self.cols.get(k) in X.columns)
        miss = [c[k] for k in self.REQUIRED if not have(k)] + [w for w in self.water_cols if w not in X.columns]
        if miss:
            raise KeyError(f"X is missing required columns: {miss}")
        ids = X.index.get_level_values(0).astype(str)
        tt = pd.to_datetime(X.index.get_level_values(1))
        if self.freq == "D":
            tt = tt.normalize()
        idx = pd.MultiIndex.from_arrays([ids, tt], names=["ID", "time"])
        sites = np.array(sorted(pd.unique(ids)))
        days = pd.date_range(tt.min(), tt.max(), freq=self.freq)

        def wide(s):
            s = pd.Series(np.asarray(s, dtype=float), index=idx)
            return s.groupby(level=[0, 1]).mean().unstack(1).reindex(index=sites, columns=days)

        ta = self._fill(wide(X[c["ta"]]))
        sw = self._fill(wide(X[c["sw"]]))
        vpd = np.clip(self._fill(wide(X[c["vpd"]])), 0, None)
        prec = np.clip(self._fill(wide(X[c["prec"]])), 0, None)
        evi_w = wide(X[c["evi"]])
        evi = self._fill(evi_w)
        tmax = self._fill(wide(X[c["tmax"]])) if have("tmax") else ta + 5.0
        tsoil = self._fill(wide(X[c["tsoil"]])) if have("tsoil") else ta
        snow = np.clip(self._fill(wide(X[c["snow"]])) / 100, 0, 1) if have("snow") else np.zeros_like(ta)
        if have("rn"):
            rn = self._fill(wide(X[c["rn"]]))
        elif have("nsw") and have("nlw"):
            rn = self._fill(wide(X[c["nsw"]])) + self._fill(wide(X[c["nlw"]]))
        else:
            rn = 0.6 * sw
        wind = self._fill(wide(X[c["wind"]])) if have("wind") else np.full_like(ta, 2.0)
        water = np.stack([self._fill(self._rel(wide(X[w]))) for w in self.water_cols], 1)   # [S, n_water, T]
        pet = makkink_pet(ta, sw)
        par = 0.45 * sw * 0.0864
        P = {"PAR": par, "T": ta, "Tmax": tmax, "Tsoil": tsoil, "VPD": vpd, "EVI2": evi, "W": water,
             "WB": self._fill(self._rel(pd.DataFrame(prec - pet, index=sites, columns=days))),
             "snow": snow, "Rn": rn, "wind": wind}

        first = pd.DataFrame({k: X[c[k]].to_numpy() for k in ("igbp", "koppen", "dem", "lat") if have(k)},
                             index=ids).groupby(level=0).first().reindex(sites)
        ev = evi_w.to_numpy(np.float64)
        with np.errstate(all="ignore"):
            st = pd.DataFrame({
                "igbp": first["igbp"].astype(str).to_numpy(),
                "kg": first["koppen"].astype(str).to_numpy() if have("koppen") else "NA",
                "DEM": first["dem"].astype(float).to_numpy() if have("dem") else 0.0,
                "abs_lat": first["lat"].abs().to_numpy() if have("lat") else 0.0,
                "T_mean": ta.mean(1), "P_mean": prec.mean(1), "PET_mean": pet.mean(1),
                "aridity": np.log((prec.mean(1) + 0.1) / (pet.mean(1) + 0.1)),
                "VPD_mean": vpd.mean(1), "PAR_mean": par.mean(1),
                "EVI2_mean": np.nanmean(ev, 1), "EVI2_p95": np.nanpercentile(ev, 95, axis=1),
                "EVI2_amp": np.nanpercentile(ev, 95, axis=1) - np.nanpercentile(ev, 5, axis=1),
            }, index=sites)
            for col in self.static_extra:
                st[col] = pd.Series(X[col].to_numpy(float), index=ids).groupby(level=0).mean().reindex(sites).to_numpy()

        Y = {}
        if y is not None:
            y = y.copy()
            y.index = idx
            for cols_k in self.TARGETS.values():
                for col in cols_k:
                    if col in y.columns:
                        Y[col] = wide(y[col]).to_numpy(np.float64)
        si, ti = pd.Index(sites).get_indexer(ids), days.get_indexer(tt)
        if (ti < 0).any():
            raise ValueError("Time stamps of X do not match freq (for weekly data set freq='7D' with equal spacing)")
        missing_opt = [c[k] for k in ("tmax", "tsoil", "snow", "rn", "wind", "lat", "koppen", "dem")
                       if not have(k)]
        return dict(sites=sites, days=days, P=P, static=st, Y=Y, si=si, ti=ti, missing=missing_opt)

    def _tensors(self, D, fit=False):
        dev = self.device
        st = D["static"]
        num_cols = self.NUM_STATIC + self.static_extra
        if fit:
            self.vocab_ = {k: {v: i + 1 for i, v in enumerate(sorted(st[k].unique()))} for k in ("igbp", "kg")}
            num = st[num_cols].astype(float)
            self.mu_, self.sd_ = num.mean(), num.std().replace(0, 1).fillna(1)
        num = ((st[num_cols].astype(float) - self.mu_) / self.sd_).fillna(0).to_numpy(np.float32)
        C = {"num": torch.tensor(num, device=dev),
             "igbp": torch.tensor(st["igbp"].map(self.vocab_["igbp"]).fillna(0).astype(int).to_numpy(), device=dev),
             "kg": torch.tensor(st["kg"].map(self.vocab_["kg"]).fillna(0).astype(int).to_numpy(), device=dev),
             "T_mean_raw": torch.tensor(st["T_mean"].to_numpy(np.float32), device=dev)}
        P = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in D["P"].items()}
        Y = {k: torch.tensor(np.nan_to_num(v), dtype=torch.float32, device=dev) for k, v in D["Y"].items()}
        M = {k: torch.tensor(np.isfinite(v), dtype=torch.float32, device=dev) for k, v in D["Y"].items()}
        return P, C, Y, M

    # ------------------------------------------------------------ training
    def _loss(self, out, Y, M, Ws):
        parts, total = {}, 0.0
        for key, cols in self.targets_.items():
            ls = []
            for col in cols:
                w = M[col] * Ws[:, None]
                if w.sum() > 0:
                    ls.append((w * (out[key] - Y[col]) ** 2).sum() / w.sum())
            if ls:
                parts[key] = torch.stack(ls).mean()
                total = total + self.weights.get(key, 0.0) * parts[key] / self.var_[key]
        return total, parts

    def fit(self, X, y):
        t0 = time.time()
        D = self._panel(X, y)
        self.targets_ = {k: [c for c in v if c in D["Y"]] for k, v in self.TARGETS.items()}
        self.targets_ = {k: v for k, v in self.targets_.items() if v and self.weights.get(k, 0) > 0}
        if not self.targets_:
            raise KeyError(f"y has no usable target column: {sum(self.TARGETS.values(), [])}")
        self.var_ = {k: float(np.nanmean([np.nanvar(D["Y"][c]) for c in v])) for k, v in self.targets_.items()}
        P, C, Y, M = self._tensors(D, fit=True)
        self.static_fit_, self.C_fit_ = D["static"], C
        anyobs = torch.stack([M[c] for c in sum(self.targets_.values(), [])]).amax(0)
        nobs = anyobs.sum(1)
        Ws = torch.where(nobs > 0, 1 / torch.sqrt(nobs.clamp(min=1)), torch.zeros_like(nobs))   # site-balanced weights
        if self.verbose:
            print(f"Panel {len(D['sites'])} sites x {len(D['days'])} steps; targets {self.targets_}; "
                  f"water channels {self.water_cols}; missing optional columns {D['missing'] or 'none'}; "
                  f"setup {time.time() - t0:.0f} s", flush=True)

        sub = lambda d, i: {k: v[i] for k, v in d.items()}  # noqa: E731
        self.nets_, self.history_ = [], []
        for mi in range(self.n_models):
            torch.manual_seed(self.seed + mi)
            rng = np.random.default_rng(self.seed + mi)
            perm = rng.permutation(np.where(nobs.cpu().numpy() > 0)[0])
            nv = max(1, int(round(self.val_frac * len(perm))))
            va = torch.as_tensor(np.sort(perm[:nv]), device=self.device)
            tr = torch.as_tensor(np.sort(perm[nv:]), device=self.device)
            Ptr, Ctr, Ytr, Mtr, Wtr = sub(P, tr), sub(C, tr), sub(Y, tr), sub(M, tr), Ws[tr]
            Pva, Cva, Yva, Mva, Wva = sub(P, va), sub(C, va), sub(Y, va), sub(M, va), Ws[va]

            net = _HybridNet(len(self.vocab_["igbp"]) + 1, len(self.vocab_["kg"]) + 1,
                             len(self.NUM_STATIC) + len(self.static_extra), len(self.water_cols),
                             self.K, self.hidden, self.dropout).to(self.device)
            ctx_ids = {id(p) for p in net.ctx_parameters()}
            opt = torch.optim.AdamW([
                {"params": net.ctx_parameters(), "weight_decay": self.weight_decay},
                {"params": [p for p in net.parameters() if id(p) not in ctx_ids], "weight_decay": 0.0}],
                lr=self.lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.max_epochs)
            best, best_state, bad, hist = np.inf, None, 0, []
            t1 = time.time()
            for ep in range(self.max_epochs):
                net.train()
                opt.zero_grad()
                loss, _ = self._loss(net(Ptr, Ctr, self.dt), Ytr, Mtr, Wtr)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                sched.step()
                if ep % self.eval_every == 0 or ep == self.max_epochs - 1:
                    net.eval()
                    with torch.no_grad():
                        vl, vp = self._loss(net(Pva, Cva, self.dt), Yva, Mva, Wva)
                    vl = float(vl)
                    hist.append({"epoch": ep, "train": float(loss), "val": vl,
                                 **{f"val_RMSE_{k}": v.sqrt().item() for k, v in vp.items()}})
                    if vl < best - 1e-5:
                        best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
                    else:
                        bad += 1
                    if self.verbose and ep % (self.eval_every * 10) == 0:
                        print(f"  model {mi + 1}/{self.n_models} epoch {ep:4d}  train {float(loss):.4f}  val {vl:.4f}  "
                              + "  ".join(f"{k} RMSE {v.sqrt().item():.2f}" for k, v in vp.items()), flush=True)
                    if bad >= self.patience:
                        break
            if best_state is not None:
                net.load_state_dict(best_state)
            net.eval()
            self.nets_.append(net)
            self.history_.append(pd.DataFrame(hist))
            if self.verbose:
                print(f"  model {mi + 1} stopped at epoch {ep}, best val {best:.4f}, {time.time() - t1:.0f} s",
                      flush=True)

        with torch.no_grad():
            dw = torch.stack([n(P, C, self.dt)["D_w"] for n in self.nets_]).mean(0)[anyobs > 0].cpu().numpy()
        self.dw_q_ = {f"D_w P{q}": float(np.percentile(dw, q)) for q in (10, 50, 90)}
        return self

    # ------------------------------------------------------------ prediction
    @torch.no_grad()
    def predict(self, X, components=False):
        """Ensemble-mean GPP, Reco, NEE and LE on the index of X; components=True also returns every factor."""
        D = self._panel(X)
        P, C, _, _ = self._tensors(D)
        outs = [n(P, C, self.dt) for n in self.nets_]
        si = torch.as_tensor(D["si"], device=self.device)
        ti = torch.as_tensor(D["ti"], device=self.device)
        keys = list(outs[0]) if components else ["GPP", "Reco", "NEE", "LE"]
        res = {k: torch.stack([o[k] for o in outs]).mean(0)[si, ti].cpu().numpy() for k in keys}
        return pd.DataFrame(res, index=X.index)

    # ------------------------------------------------------------ interpretation
    @torch.no_grad()
    def site_params(self):
        """Site parameters of the training sites (ensemble mean)."""
        ps = [n.context(self.C_fit_) for n in self.nets_]
        out = pd.DataFrame({k: torch.stack([p[k] for p in ps]).mean(0).cpu().numpy() for k in ps[0]},
                           index=self.static_fit_.index)
        return pd.concat([self.static_fit_[["igbp", "kg"]], out], axis=1)

    @torch.no_grad()
    def global_params(self):
        """Global parameters, memory time scales and water-channel weights, one row per ensemble member."""
        rows = []
        for n in self.nets_:
            r = {k: v.item() for k, v in n.globals_().items()}
            for j, wc in enumerate(self.water_cols):
                r.update({f"T_{wc}_{i + 1}": v for i, v in enumerate(torch.exp(n.logT_eff(n.logT_w[j])).tolist())})
            r.update({f"T_WB_{i + 1}": v for i, v in enumerate(torch.exp(n.logT_eff(n.logT_wb)).tolist())})
            r["T_coldS"] = torch.exp(n.logT_S).item()
            r["T_heatH"] = torch.exp(n.logT_H).item()
            wts = n.water_weights().tolist()
            names = [f"{wc}_{i + 1}" for wc in self.water_cols for i in range(n.K)] + [f"WB_{i + 1}" for i in range(n.K)]
            r.update({f"wt_{nm}": v for nm, v in zip(names, wts)})
            r["p_shape"] = (1 + 2 * torch.sigmoid(n.z_p)).item()
            rows.append(r)
        return pd.DataFrame(rows)

    @torch.no_grad()
    def curves(self):
        """Response functions (site parameters at their median), averaged over members; returns dict[str, DataFrame]."""
        dev, res = self.device, []
        for n in self.nets_:
            cp = {k: v.median() for k, v in n.context(self.C_fit_).items()}
            g = n.globals_()
            K, nw = n.K, n.n_water
            o = {}
            T = torch.linspace(-10, 45, 111, device=dev)
            o["temperature"] = pd.DataFrame({
                "T": T.cpu().numpy(),
                **{f"f_T_GPP (T30 anom {a:+d})": n.f_temp(T, (cp["Topt0"] + g["b_acc"] * a).clamp(5, 40),
                                                          cp["w_lo"], cp["w_hi"]).cpu().numpy() for a in (-5, 0, 5)},
                "f_T_Reco": n.f_resp_temp(T, cp["E0"], cp["T_hiR"], cp["w_hiR"]).cpu().numpy()})
            vpd = torch.linspace(0, 40, 101, device=dev)
            hv = n.h_v((vpd / 10)[:, None]) - n.h_v(torch.zeros(1, 1, device=dev))
            o["vpd"] = pd.DataFrame({"VPD": vpd.cpu().numpy(), **{
                f"f_VPD ({k})": torch.exp(-cp["a_v"] * (1 + cp["b_v"] * q) * hv).cpu().numpy()
                for k, q in self.dw_q_.items()}})
            w = torch.linspace(-0.2, 1.2, 101, device=dev)
            dry = (1 - w)[:, None].repeat(1, (nw + 1) * K)                    # all channels drier or wetter together
            dw = n.water_stress(dry)
            o["water"] = pd.DataFrame({"wetness_rel (all channels)": w.cpu().numpy(), "D_w": dw.cpu().numpy(),
                                       "f_W_GPP": torch.exp(-cp["a_w"] * dw).cpu().numpy(),
                                       "f_W_Reco": torch.exp(-cp["a_wR"] * dw).cpu().numpy()})
            Hh = torch.linspace(0, 10, 101, device=dev)
            S = torch.linspace(-15, 15, 121, device=dev)
            o["heat"] = pd.DataFrame({"H (degC above T_crit, filtered)": Hh.cpu().numpy(),
                                      "f_heat": torch.exp(-cp["a_h"] * Hh / 5).cpu().numpy()})
            o["cold"] = pd.DataFrame({"S (filtered air T, degC)": S.cpu().numpy(),
                                      "f_cold (no snow, warm soil)": torch.sigmoid((S - cp["S_c"]) / g["ramp_S"]).cpu().numpy()})
            res.append(o)
        return {k: pd.concat([r[k] for r in res]).groupby(level=0).mean() for k in res[0]}
