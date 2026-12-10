"""
generate_plant_data.py
----------------------
Creates one year of realistic (synthetic) daily DCS data for ONE heat exchanger
in the crude preheat train of a Crude Distillation Unit (CDU).

Why synthetic?  Real refinery data is confidential. The generator uses known
"true" fouling parameters, so we can check whether the analysis script recovers
them (method validation).

Exchanger E-101 (shell & tube, treated as counter-current):
    Tube side  (cold) : Desalted crude oil         -> gets heated
    Shell side (hot)  : Vacuum residue (VR) product -> gets cooled

Realistic features built in:
  * Fouling follows the Kern-Seaton model  Rf(t) = Rf_inf (1 - exp(-t/tau))
  * Mechanical cleaning on day 200 (Rf resets to ~0)
  * CLEAN U changes with flow rate (film coefficients h ~ velocity^n),
    so a throughput cut (days 100-130) lowers U even without extra fouling
  * Instrument noise and two instrument faults that the analysis must catch
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# ---------------- Design data (typical CDU preheat exchanger) ----------------
AREA = 450.0            # m2, heat transfer area
RF_INF = 6.0e-4         # m2.K/W, asymptotic fouling resistance  (TRUE value)
TAU = 180.0             # days, fouling time constant           (TRUE value)
CLEANING_DAY = 200      # day on which exchanger was cleaned

CP_CRUDE = 2300.0       # J/kg.K
CP_VR = 2600.0          # J/kg.K

# Film coefficients at design flow (datasheet) and their flow exponents
M_CRUDE_DES, H_TUBE_DES, N_TUBE = 105.0, 800.0, 0.8     # Dittus-Boelter, h ~ Re^0.8
M_VR_DES, H_SHELL_DES, N_SHELL = 48.0, 900.0, 0.55      # Kern shell side, h ~ Re^0.55

DAYS = 365


def u_clean(m_crude, m_vr):
    """Clean U from film coefficients corrected for actual flow (wall resistance neglected)."""
    h_i = H_TUBE_DES * (m_crude / M_CRUDE_DES) ** N_TUBE
    h_o = H_SHELL_DES * (m_vr / M_VR_DES) ** N_SHELL
    return 1.0 / (1.0 / h_i + 1.0 / h_o)


def counterflow_outlets(m_h, cp_h, th_in, m_c, cp_c, tc_in, U, A):
    """Effectiveness-NTU method for a counter-current exchanger."""
    C_h, C_c = m_h * cp_h, m_c * cp_c
    C_min, C_max = min(C_h, C_c), max(C_h, C_c)
    Cr = C_min / C_max
    NTU = U * A / C_min
    eff = (1 - np.exp(-NTU * (1 - Cr))) / (1 - Cr * np.exp(-NTU * (1 - Cr)))
    Q = eff * C_min * (th_in - tc_in)
    return th_in - Q / C_h, tc_in + Q / C_c, Q


def main():
    rows = []
    for day in range(DAYS):
        t_since_clean = day if day < CLEANING_DAY else day - CLEANING_DAY
        rf_true = RF_INF * (1 - np.exp(-t_since_clean / TAU))

        # Normal operating variation; throughput cut of ~15 % on days 100-130
        turndown = 0.85 if 100 <= day < 130 else 1.0
        m_crude = rng.normal(105.0, 3.0) * turndown     # kg/s
        m_vr = rng.normal(48.0, 2.0) * turndown         # kg/s
        tc_in = rng.normal(135.0, 3.0)                  # degC crude inlet
        th_in = rng.normal(330.0, 4.0)                  # degC VR inlet

        U_true = 1.0 / (1.0 / u_clean(m_crude, m_vr) + rf_true)
        th_out, tc_out, _ = counterflow_outlets(
            m_vr, CP_VR, th_in, m_crude, CP_CRUDE, tc_in, U_true, AREA)

        # Instrument noise (thermocouples +/-0.5 C, flowmeters +/-1 %)
        row = {
            "day": day,
            "crude_flow_kg_s": m_crude * rng.normal(1, 0.01),
            "vr_flow_kg_s": m_vr * rng.normal(1, 0.01),
            "crude_T_in_C": tc_in + rng.normal(0, 0.5),
            "crude_T_out_C": tc_out + rng.normal(0, 0.5),
            "vr_T_in_C": th_in + rng.normal(0, 0.5),
            "vr_T_out_C": th_out + rng.normal(0, 0.5),
        }
        # Instrument faults the analysis must detect and reject
        if 60 <= day < 65:          # crude-outlet thermocouple drifting high
            row["crude_T_out_C"] += 6.0
        if 280 <= day < 283:        # VR flowmeter reading low (partly plugged)
            row["vr_flow_kg_s"] *= 0.85
        rows.append(row)

    df = pd.DataFrame(rows).round(2)
    out = Path(__file__).parent / "data" / "E101_daily_data.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} days of data -> {out}")


if __name__ == "__main__":
    main()
