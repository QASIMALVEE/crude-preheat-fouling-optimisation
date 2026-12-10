# Fouling Monitoring & Cleaning-Schedule Optimisation of a Crude Preheat Train Exchanger

**Domain:** Refinery – Crude Distillation Unit (CDU) · Heat Transfer · Energy Efficiency · Process Economics
**Tools:** Python (NumPy, SciPy, Pandas, Matplotlib)

## 1. Problem statement
In every refinery CDU, cold crude oil (~135 °C) is heated by hot product streams in a
**preheat train** of shell-and-tube exchangers before it enters the furnace. Over time,
asphaltenes, coke, salts and corrosion products deposit on the exchanger tubes (**fouling**).
This:

* lowers the overall heat-transfer coefficient **U**,
* lowers the **furnace coil-inlet temperature (CIT)**,
* forces the furnace to burn **more fuel** → more cost and more **CO₂**,
* and in bad cases limits crude throughput.

Cleaning restores performance, but each cleaning costs money (bundle pulling,
hydro-jetting, bypass/throughput loss). **So: when is the right time to clean?**

## 2. What the project does
| Step | Calculation | Formula / method |
|---|---|---|
| 0 | **Data validation** – reject days where hot-side and cold-side duty disagree by > 5 % | Q_hot vs Q_cold |
| 1 | Heat duty (reconciled average of both sides) | Q = ṁ·Cp·ΔT |
| 2 | Driving force | LMTD (counter-current) |
| 3 | Actual performance | U = Q / (A·LMTD) |
| 4 | Fouling resistance, with **clean U corrected for actual flow** | R_f = 1/U − 1/U_clean(ṁ) , h ∝ Re^n |
| 5 | Fit fouling model (Kern–Seaton) with parameter uncertainty | R_f(t) = R_f∞ (1 − e^(−t/τ)) |
| 6 | Energy penalty | lost duty (ε-NTU) → extra furnace fuel → ₹ and CO₂ |
| 7 | Optimise cleaning interval | minimise (C_clean + Σ penalty) / T |
| 8 | **Sensitivity** to cleaning cost and fuel price | re-optimise over a grid |
| 9 | **Recommendation** – is cleaning due or overdue today? | days since cleaning vs optimum |

The script also **detects cleanings automatically** from the sudden fall in R_f.

### Why correct the clean U for flow?
Film coefficients depend on velocity (tube side h ∝ Re^0.8, shell side h ∝ Re^0.55). When
throughput is cut, U falls **even if no extra fouling occurred**. If you compare against a
fixed design U, that drop looks like fouling. In this data, a 15 % throughput cut (days
100–130) would have looked like **+2.8×10⁻⁴ m²K/W of fake fouling**, almost half of the real
asymptotic value. Panel 2 of the dashboard shows the wrong (grey) and corrected (orange) values.

## 3. Key results (exchanger E-101, 1 year of daily data)
| Result | Value |
|---|---|
| Heat-balance error, valid days | 1.3 % mean |
| Bad-data days rejected | 13 (incl. a 5-day thermocouple drift and a 3-day flowmeter fault) |
| Fitted model | R_f∞ = (6.2 ± 0.2)×10⁻⁴ m²K/W, τ = 188 ± 10 days, R² = 0.96 |
| Validation (true values used to generate data) | R_f∞ = 6.0×10⁻⁴, τ = 180 days ✔ |
| Yearly fouling penalty | 567 t extra fuel · ₹2.7 crore · 1,785 t CO₂ · CIT loss 2.7 °C avg |
| **Optimum cleaning interval** | **~132 days (≈ 4 months)** |
| Saving vs once-a-year cleaning | **≈ ₹0.94 crore/year and ~1,300 t CO₂/year — one exchanger** |
| Sensitivity | optimum 75–237 days across ₹30–100 lakh/cleaning and ₹36–60/kg fuel |
| Status at end of data | 164 days since cleaning → **overdue by 32 days** |

A CDU preheat train has 15–25 such exchangers, so the refinery-level impact is much larger.

![dashboard](results/E101_dashboard.png)

## 4. How to run
```
pip install -r requirements.txt
python generate_plant_data.py     # creates data/E101_daily_data.csv
python fouling_monitor.py         # creates results/ (dashboard, CSV, summary)
```
To use real plant data, replace the CSV with DCS/PI historian daily averages using
the same column names, and update the datasheet values at the top of `fouling_monitor.py`.

## 5. Files
```
generate_plant_data.py   synthetic DCS data (physics-based, flow effects, noise, instrument faults)
fouling_monitor.py       validation, monitoring, model fitting, economics, optimisation, sensitivity
data/                    input data
results/                 E101_dashboard.png, E101_performance.csv, summary.txt
```

## 6. Assumptions & limitations
* Data is synthetic (real refinery data is confidential); the method was validated by
  checking that it **recovers the fouling parameters used to generate the data**.
* Exchanger treated as pure counter-current (F = 1). A real 1-2 shell & tube needs the LMTD
  correction factor F (typically 0.8–0.95).
* Constant Cp; wall resistance neglected; no pressure-drop / throughput-limit penalty
  (so savings are conservative).
* Cleaning assumed to restore the exchanger fully.
* Single exchanger; a full study would model the whole train (one exchanger's outlet is the next one's inlet).
* The optimum is a **range, not one number** – the cost curve is flat near the minimum
  (any interval from about 105 to 170 days costs within 2 % of the optimum), so cleaning can be aligned with planned
  shutdowns or low-throughput periods.
* Fuel ₹48/kg, LHV 40.6 MJ/kg, furnace η 88 %, cleaning ₹60 lakh – all editable at the top of the script.

## 7. Future scope
* Network-level cleaning scheduling (which exchanger first) – MILP.
* Ebert–Panchal **threshold fouling model** (depends on wall temperature and velocity) to
  find operating conditions that *prevent* fouling.
* Online soft-sensor linked to the refinery historian; alert when cleaning is due.
* Antifoulant chemical dosing cost vs benefit.
