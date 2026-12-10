"""
fouling_monitor.py
------------------
Crude Preheat Train Fouling Monitoring & Cleaning-Schedule Optimisation
for exchanger E-101 of a Crude Distillation Unit (CDU).

Pipeline (each step is plain chemical-engineering math):
  0. Data validation    heat balance hot side vs cold side; reject days > 5 % error
  1. Heat duty          Q  = m * Cp * dT
  2. Driving force      LMTD (counter-current)
  3. Performance        U  = Q / (A * LMTD)
  4. Fouling resistance Rf = 1/U - 1/U_clean(flow)   <- clean U corrected for actual flow
  5. Fouling model      Rf(t) = Rf_inf (1 - e^(-t/tau))   (Kern-Seaton fit)
  6. Energy penalty     heat lost in E-101 is made up in the CDU furnace
                        -> extra fuel, extra cost (Rs), extra CO2
  7. Optimisation       cleaning interval T that minimises
                        average cost per day = (cleaning cost + fuel penalty over T) / T
  8. Sensitivity        how the optimum moves with cleaning cost and fuel price
  9. Recommendation     is the next cleaning due / overdue?

Run:  python fouling_monitor.py          (after generate_plant_data.py)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = Path(__file__).parent

# ---------------- Exchanger datasheet ----------------
AREA = 450.0          # m2
CP_CRUDE = 2300.0     # J/kg.K
CP_VR = 2600.0        # J/kg.K
# Film coefficients at design flow and flow exponents (from the exchanger datasheet / HTRI run)
M_CRUDE_DES, H_TUBE_DES, N_TUBE = 105.0, 800.0, 0.8     # tube side, Dittus-Boelter h ~ Re^0.8
M_VR_DES, H_SHELL_DES, N_SHELL = 48.0, 900.0, 0.55      # shell side, Kern method h ~ Re^0.55

# ---------------- Economic & environmental basis ----------------
FURNACE_EFF = 0.88            # CDU furnace thermal efficiency
FUEL_LHV = 40.6e6             # J/kg, fuel oil
FUEL_PRICE = 48.0             # Rs/kg  (~ Rs 48,000 per tonne)
CO2_PER_KG_FUEL = 3.15        # kg CO2 / kg fuel oil
CLEANING_COST = 60.0e5        # Rs per cleaning: bundle pulling + hydro-jetting + throughput loss while bypassed
HB_LIMIT_PCT = 5.0            # max acceptable heat-balance error
SECONDS_PER_DAY = 86400


# =============================================================================
# Core heat-transfer functions
# =============================================================================
def u_clean(m_crude, m_vr):
    """Clean U at the ACTUAL flows: film coefficients scale with velocity."""
    h_i = H_TUBE_DES * (m_crude / M_CRUDE_DES) ** N_TUBE
    h_o = H_SHELL_DES * (m_vr / M_VR_DES) ** N_SHELL
    return 1.0 / (1.0 / h_i + 1.0 / h_o)


U_CLEAN_DESIGN = u_clean(M_CRUDE_DES, M_VR_DES)


def lmtd_counterflow(th_in, th_out, tc_in, tc_out):
    dt1 = th_in - tc_out
    dt2 = th_out - tc_in
    return (dt1 - dt2) / np.log(dt1 / dt2)


def counterflow_duty(m_h, cp_h, th_in, m_c, cp_c, tc_in, U, A):
    """Heat duty (W) from the effectiveness-NTU method, counter-current."""
    C_h, C_c = m_h * cp_h, m_c * cp_c
    C_min, C_max = np.minimum(C_h, C_c), np.maximum(C_h, C_c)
    Cr = C_min / C_max
    NTU = U * A / C_min
    eff = (1 - np.exp(-NTU * (1 - Cr))) / (1 - Cr * np.exp(-NTU * (1 - Cr)))
    return eff * C_min * (th_in - tc_in)


def kern_seaton(t, rf_inf, tau):
    return rf_inf * (1 - np.exp(-t / tau))


def fuel_from_lost_duty(q_watts):
    """Extra furnace fuel in kg/day for a continuous lost duty in W."""
    return q_watts * SECONDS_PER_DAY / (FURNACE_EFF * FUEL_LHV)


# =============================================================================
# Step 0-6 : validation and performance monitoring
# =============================================================================
def monitor(df):
    df = df.copy()
    df["Q_crude_MW"] = df.crude_flow_kg_s * CP_CRUDE * (df.crude_T_out_C - df.crude_T_in_C) / 1e6
    df["Q_vr_MW"] = df.vr_flow_kg_s * CP_VR * (df.vr_T_in_C - df.vr_T_out_C) / 1e6
    df["heat_balance_err_pct"] = 100 * (df.Q_vr_MW - df.Q_crude_MW) / df.Q_vr_MW
    df["valid"] = df.heat_balance_err_pct.abs() <= HB_LIMIT_PCT
    df["Q_MW"] = (df.Q_crude_MW + df.Q_vr_MW) / 2           # reconcile both sides

    df["LMTD_C"] = lmtd_counterflow(df.vr_T_in_C, df.vr_T_out_C, df.crude_T_in_C, df.crude_T_out_C)
    df["U_W_m2K"] = df.Q_MW * 1e6 / (AREA * df.LMTD_C)
    df["U_clean_W_m2K"] = u_clean(df.crude_flow_kg_s, df.vr_flow_kg_s)
    df["Rf_m2K_W"] = 1 / df.U_W_m2K - 1 / df.U_clean_W_m2K
    df["Rf_naive_m2K_W"] = 1 / df.U_W_m2K - 1 / U_CLEAN_DESIGN    # what you'd get ignoring flow effect

    # Duty the exchanger WOULD have delivered if clean, at today's flows and inlet temperatures
    q_clean = counterflow_duty(df.vr_flow_kg_s, CP_VR, df.vr_T_in_C,
                               df.crude_flow_kg_s, CP_CRUDE, df.crude_T_in_C, df.U_clean_W_m2K, AREA)
    df["Q_lost_MW"] = (q_clean / 1e6 - df.Q_MW).clip(lower=0)

    # Bad-data days: don't trust their calculated values -> interpolate from neighbours
    for col in ["U_W_m2K", "Rf_m2K_W", "Q_lost_MW"]:
        df[col + "_clean"] = df[col].where(df.valid).interpolate(limit_direction="both")

    df["CIT_drop_C"] = df.Q_lost_MW_clean * 1e6 / (df.crude_flow_kg_s * CP_CRUDE)  # furnace coil-inlet temp loss
    df["extra_fuel_kg_day"] = fuel_from_lost_duty(df.Q_lost_MW_clean * 1e6)
    df["extra_cost_Rs_day"] = df.extra_fuel_kg_day * FUEL_PRICE
    df["extra_CO2_kg_day"] = df.extra_fuel_kg_day * CO2_PER_KG_FUEL
    return df


def detect_cleanings(df, drop_fraction=0.5):
    """A cleaning shows up as a sudden large fall in Rf (valid days only)."""
    v = df[df.valid]
    rf = v.Rf_m2K_W.values
    threshold = drop_fraction * v.Rf_m2K_W.rolling(7, center=True, min_periods=1).mean().max()
    return [int(v.day.iloc[i]) for i in range(1, len(v)) if rf[i - 1] - rf[i] > threshold]


# =============================================================================
# Step 5 : fit the fouling model
# =============================================================================
def segments(df, cleanings):
    starts = [0] + cleanings
    ends = cleanings + [int(df.day.max()) + 1]
    return list(zip(starts, ends))


def fit_fouling(df, cleanings):
    t_all, rf_all = [], []
    for s, e in segments(df, cleanings):
        seg = df[(df.day >= s) & (df.day < e) & df.valid]
        t_all.append(seg.day.values - s)
        rf_all.append(seg.Rf_m2K_W.values)
    t_all, rf_all = np.concatenate(t_all), np.concatenate(rf_all)
    (rf_inf, tau), cov = curve_fit(kern_seaton, t_all, rf_all, p0=[1e-3, 60],
                                   bounds=([0, 1], [1e-2, 1000]))
    rf_inf_sd, tau_sd = np.sqrt(np.diag(cov))
    pred = kern_seaton(t_all, rf_inf, tau)
    r2 = 1 - np.sum((rf_all - pred) ** 2) / np.sum((rf_all - rf_all.mean()) ** 2)
    return dict(rf_inf=rf_inf, tau=tau, rf_inf_sd=rf_inf_sd, tau_sd=tau_sd, r2=r2)


# =============================================================================
# Step 7-8 : cleaning-cycle optimisation and sensitivity
# =============================================================================
def daily_penalty_curve(df, fit, max_days=500):
    """Extra fuel (kg/day) on day t after a cleaning, at the average operating point."""
    v = df[df.valid]
    m_c, m_h = v.crude_flow_kg_s.mean(), v.vr_flow_kg_s.mean()
    tc_in, th_in = v.crude_T_in_C.mean(), v.vr_T_in_C.mean()
    uc = u_clean(m_c, m_h)
    t = np.arange(max_days)
    U_t = 1 / (1 / uc + kern_seaton(t, fit["rf_inf"], fit["tau"]))
    q_clean = counterflow_duty(m_h, CP_VR, th_in, m_c, CP_CRUDE, tc_in, uc, AREA)
    q_t = counterflow_duty(m_h, CP_VR, th_in, m_c, CP_CRUDE, tc_in, U_t, AREA)
    return fuel_from_lost_duty(q_clean - q_t)


def average_cost(fuel_kg_day, T, cleaning_cost=CLEANING_COST, fuel_price=FUEL_PRICE):
    """Average Rs/day over a cycle of T days (penalty summed over days 0..T-1)."""
    T = np.asarray(T)
    cum = np.concatenate([[0.0], np.cumsum(fuel_kg_day * fuel_price)])
    return (cleaning_cost + cum[T]) / T


def optimise(fuel_kg_day, cleaning_cost=CLEANING_COST, fuel_price=FUEL_PRICE, t_min=15):
    cycles = np.arange(t_min, len(fuel_kg_day) + 1)
    avg = average_cost(fuel_kg_day, cycles, cleaning_cost, fuel_price)
    i = int(np.argmin(avg))
    return int(cycles[i]), float(avg[i]), cycles, avg


def sensitivity(fuel_kg_day):
    cleaning_costs = np.linspace(30e5, 100e5, 15)
    fuel_prices = [36.0, 48.0, 60.0]
    return cleaning_costs, {p: [optimise(fuel_kg_day, c, p)[0] for c in cleaning_costs] for p in fuel_prices}


# =============================================================================
# Reporting
# =============================================================================
def make_plots(df, cleanings, fit, opt, sens, out):
    best, best_cost, cycles, avg = opt
    bad = df[~df.valid]
    fig, ax = plt.subplots(2, 3, figsize=(19, 10))
    fig.suptitle("E-101 Crude Preheat Exchanger - Fouling Monitoring & Cleaning Optimisation",
                 fontsize=15, fontweight="bold")

    a = ax[0, 0]
    a.plot(df.day, df.U_clean_W_m2K, color="green", lw=1, alpha=.7, label="Clean U at actual flow")
    a.plot(df.day[df.valid], df.U_W_m2K[df.valid], ".", ms=3, color="#1f77b4", label="Calculated U (valid days)")
    a.plot(bad.day, bad.U_W_m2K, "x", color="red", ms=6, label="Rejected (bad heat balance)")
    a.axvspan(100, 130, color="gold", alpha=.15, label="Throughput cut")
    for c in cleanings:
        a.axvline(c, color="red", ls=":", label="Cleaning detected" if c == cleanings[0] else None)
    a.set(title="1. Overall heat-transfer coefficient", xlabel="Day", ylabel="U  (W/m²·K)")
    a.legend(fontsize=8, loc="lower left"); a.grid(alpha=.3)

    a = ax[0, 1]
    v = df[df.valid]
    a.plot(v.day, v.Rf_naive_m2K_W * 1e4, ".", ms=2, color="gray", alpha=.5,
           label="Rf with constant design U (wrong)")
    a.plot(v.day, v.Rf_m2K_W * 1e4, ".", ms=3, color="#ff7f0e", label="Rf with flow-corrected U")
    for i, (s, e) in enumerate(segments(df, cleanings)):
        tt = np.arange(s, e)
        a.plot(tt, kern_seaton(tt - s, fit["rf_inf"], fit["tau"]) * 1e4, "k-", lw=2,
               label=f"Kern-Seaton fit (Rf∞={fit['rf_inf']*1e4:.1f}e-4, τ={fit['tau']:.0f} d)" if i == 0 else None)
    a.axvspan(100, 130, color="gold", alpha=.15)
    a.set(title="2. Fouling resistance", xlabel="Day", ylabel="Rf  (×10⁻⁴ m²·K/W)")
    a.legend(fontsize=8, loc="upper left"); a.grid(alpha=.3)

    a = ax[0, 2]
    a.plot(df.day, df.heat_balance_err_pct, ".", ms=3, color="#1f77b4")
    a.plot(bad.day, bad.heat_balance_err_pct, "x", color="red", ms=7, label="Rejected days")
    a.axhspan(-HB_LIMIT_PCT, HB_LIMIT_PCT, color="green", alpha=.08, label=f"±{HB_LIMIT_PCT:.0f} % acceptance band")
    a.set(title="3. Data validation: heat-balance error", xlabel="Day", ylabel="(Q_hot − Q_cold)/Q_hot  (%)")
    a.legend(fontsize=8); a.grid(alpha=.3)

    a = ax[1, 0]
    a.plot(df.day, df.extra_cost_Rs_day / 1e3, color="#d62728", lw=1)
    a.fill_between(df.day, df.extra_cost_Rs_day / 1e3, alpha=.2, color="#d62728")
    a.set(title="4. Daily penalty: extra furnace fuel cost", xlabel="Day", ylabel="Extra fuel cost (Rs '000/day)")
    a.grid(alpha=.3)

    a = ax[1, 1]
    a.plot(cycles, avg / 1e3, color="#2ca02c", lw=2)
    a.plot(best, best_cost / 1e3, "r*", ms=16, label=f"Optimum: clean every {best} days")
    a.axvline(365, color="gray", ls="--", lw=1, label="Once-a-year cleaning")
    a.set(title="5. Cleaning-interval optimisation", xlabel="Cleaning interval (days)",
          ylabel="Average total cost (Rs '000/day)", ylim=(0, best_cost / 1e3 * 3))
    a.legend(fontsize=9); a.grid(alpha=.3)

    a = ax[1, 2]
    costs, res = sens
    for price, bests in res.items():
        a.plot(costs / 1e5, bests, "o-", ms=3, label=f"Fuel Rs {price:.0f}/kg")
    a.set(title="6. Sensitivity of optimum interval", xlabel="Cost per cleaning (Rs lakh)",
          ylabel="Optimum cleaning interval (days)")
    a.legend(fontsize=9); a.grid(alpha=.3)

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    df = monitor(pd.read_csv(HERE / "data" / "E101_daily_data.csv"))
    cleanings = detect_cleanings(df)
    fit = fit_fouling(df, cleanings)
    fuel_curve = daily_penalty_curve(df, fit)
    opt = optimise(fuel_curve)
    sens = sensitivity(fuel_curve)
    best, best_cost = opt[0], opt[1]

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    df.round(6).to_csv(out_dir / "E101_performance.csv", index=False)
    make_plots(df, cleanings, fit, opt, sens, out_dir / "E101_dashboard.png")

    # Comparison with "clean once a year at turnaround"
    yearly = float(average_cost(fuel_curve, 365))
    co2_avg = lambda T: fuel_curve[:T].sum() * CO2_PER_KG_FUEL / T
    co2_saving = (co2_avg(365) - (co2_avg(best))) * 365 / 1000

    # Why flow correction matters: apparent extra fouling during the throughput cut
    cut = df[(df.day >= 100) & (df.day < 130) & df.valid]
    naive_err = (cut.Rf_naive_m2K_W - cut.Rf_m2K_W).mean()

    # Recommendation
    last_clean = cleanings[-1] if cleanings else 0
    last_day = int(df.day.max())
    since = last_day - last_clean
    status = (f"OVERDUE by {since - best} days -> plan cleaning at next opportunity"
              if since >= best else f"next cleaning due in {best - since} days")

    bad_days = df.day[~df.valid].tolist()
    lines = [
        "=" * 70,
        " E-101 CRUDE PREHEAT EXCHANGER - FOULING STUDY SUMMARY",
        "=" * 70,
        f" Data analysed                 : {len(df)} days",
        f" Heat-balance error (valid)    : {df.heat_balance_err_pct[df.valid].abs().mean():.2f} % mean",
        f" Days rejected (> {HB_LIMIT_PCT:.0f} % error)    : {len(bad_days)}  {bad_days}",
        f" Cleaning(s) detected on day   : {cleanings}",
        f" U clean (design) / U worst    : {U_CLEAN_DESIGN:.0f} / {df.U_W_m2K_clean.min():.0f} W/m2.K",
        f" Ignoring flow effect on U would over-state Rf by {naive_err*1e4:.1f}e-4 m2.K/W",
        f"   during the throughput cut (false fouling alarm)",
        "",
        " Kern-Seaton fouling model  Rf(t) = Rf_inf (1 - exp(-t/tau))",
        f"   Rf_inf = ({fit['rf_inf']*1e4:.2f} +/- {fit['rf_inf_sd']*1e4:.2f})e-4 m2.K/W",
        f"   tau    = {fit['tau']:.0f} +/- {fit['tau_sd']:.0f} days          R^2 = {fit['r2']:.3f}",
        "",
        " Penalty of fouling over the year (actual operation)",
        f"   Avg. furnace inlet temp loss : {df.CIT_drop_C.mean():.1f} degC",
        f"   Extra furnace fuel           : {df.extra_fuel_kg_day.sum()/1000:,.0f} tonnes",
        f"   Extra fuel cost              : Rs {df.extra_cost_Rs_day.sum()/1e7:,.2f} crore",
        f"   Extra CO2 emitted            : {df.extra_CO2_kg_day.sum()/1000:,.0f} tonnes",
        "",
        " Cleaning-schedule optimisation",
        f"   Cleaning cost assumed        : Rs {CLEANING_COST/1e5:.0f} lakh per cleaning",
        f"   OPTIMUM cleaning interval    : every {best} days",
        f"   Avg cost @ optimum           : Rs {best_cost/1e3:,.1f} thousand/day",
        f"   Avg cost @ yearly cleaning   : Rs {yearly/1e3:,.1f} thousand/day",
        f"   SAVING vs yearly cleaning    : Rs {(yearly-best_cost)*365/1e7:,.2f} crore/year (one exchanger)",
        f"   CO2 reduction                : {co2_saving:,.0f} tonnes/year",
        "",
        " Sensitivity (optimum interval, days)",
    ]
    costs, res = sens
    for price, bests in res.items():
        lines.append(f"   Fuel Rs {price:.0f}/kg : {bests[0]} d @ Rs {costs[0]/1e5:.0f} lakh  ...  "
                     f"{bests[-1]} d @ Rs {costs[-1]/1e5:.0f} lakh per cleaning")
    lines += [
        "",
        f" STATUS on day {last_day}: {since} days since last cleaning, "
        f"Rf = {df.Rf_m2K_W_clean.tail(7).mean()*1e4:.1f}e-4 m2.K/W",
        f"   -> {status}",
        "=" * 70,
    ]
    report = "\n".join(lines)
    print(report)
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    print(f"\nPlots  -> {out_dir / 'E101_dashboard.png'}")


if __name__ == "__main__":
    main()
