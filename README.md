# ⚡ ECM Randles Cell — Equivalent Circuit Model for Li-ion Batteries

> **Equivalent Circuit Model (ECM) implementation** — 2RC Randles cell (R0 + R1||C1 + R2||C2), EIS impedance simulation, L-BFGS-B parameter fitting, HPPC voltage response simulation, and aging parameter sweep.
> The industry-standard BMS voltage prediction model.

---

## 📊 Dashboard Output

![ECM Dashboard](p3_ecm_dashboard.png)

---

## 🎯 What This Project Does

| Module | Engineering Relevance |
|---|---|
| **EIS Simulation (Nyquist + Bode)** | Generates synthetic impedance data at 80 frequencies (1 mHz–10 kHz) |
| **ECM Parameter Fitting** | L-BFGS-B optimisation recovers R0, R1, C1, R2, C2 from EIS data |
| **HPPC Voltage Simulation** | State-space model predicts terminal voltage under pulse load |
| **Aging Parameter Sweep** | Tracks R0, R1, R2 growth and C1, C2 decline from BOL to 80% SOH |
| **Nyquist Aging Evolution** | Visualises semicircle growth across aging states |
| **Fit Accuracy Table** | Quantifies % error between true and fitted parameters |

---

## 🧠 Technical Approach

### Randles Cell Circuit

```
V_terminal = OCV − I·R0 − V1 − V2

dV1/dt = −V1/(R1·C1) + I/C1    [charge-transfer RC]
dV2/dt = −V2/(R2·C2) + I/C2    [diffusion RC]
```

| Parameter | Physical Meaning | Typical Value (NMC 18650) |
|---|---|---|
| `R0` | Ohmic: electrolyte + tabs + connectors | 25 mΩ |
| `R1` | Charge-transfer resistance | 12 mΩ |
| `C1` | Double-layer capacitance | 3 500 F |
| `R2` | Solid-state diffusion resistance | 8 mΩ |
| `C2` | Diffusion capacitance | 8 000 F |

### EIS Complex Impedance

```
Z(ω) = R0 + R1/(1 + jωR1C1) + R2/(1 + jωR2C2)
```

In the Nyquist plot:
- **High-frequency intercept** → R0 (ohmic)
- **First semicircle** → R1, C1 (charge transfer, kHz region)
- **Second semicircle** → R2, C2 (diffusion, mHz–Hz region)

### Parameter Fitting

Minimises sum of squared residuals on real and imaginary impedance components simultaneously:

```python
minimize(λ [R0,R1,C1,R2,C2]: Σ[(Z_model − Z_meas)² on real + imag],
         method="L-BFGS-B", bounds=[(1e-4, 0.2), ...])
```

Typical fit accuracy: < 2% error on all parameters from 2% noisy EIS data.

### HPPC Protocol

Standard OEM test: 1C discharge pulse → rest → 0.5C charge pulse → rest → 2C discharge pulse → long rest.
Used to identify R0 (instantaneous ohmic drop), R1 (fast RC), and R2 (slow RC) directly from time-domain voltage response.

---

## 🗂️ Repository Structure

```
ecm-randles-model/
│
├── p3_ecm_model.py              # Full ECM — EIS, fitting, HPPC, aging
│
├── data/
│   └── eis_data.csv             # 80-point synthetic EIS dataset
│
└── outputs/
    └── ecm_dashboard.png        # 8-panel ECM dashboard
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/ashkumarr123/ecm-randles-model.git
cd ecm-randles-model
```

### 2. Install dependencies
```bash
pip install numpy pandas matplotlib scipy
```

### 3. Run the model
```bash
python p3_ecm_model.py
```

### 4. Fit against your own EIS data
```python
import pandas as pd
from p3_ecm_model import fit_ecm

eis_df = pd.read_csv("your_eis.csv")
# Required columns: freq_hz, Z_real (Ω), Z_imag (Ω)
fitted = fit_ecm(eis_df)
print(fitted)  # → {"R0": ..., "R1": ..., "C1": ..., "R2": ..., "C2": ...}
```

### 5. Simulate voltage under any load
```python
from p3_ecm_model import simulate_voltage
import numpy as np

current = np.array([0]*10 + [1.1]*10 + [0]*40)  # custom HPPC profile
result  = simulate_voltage(fitted, current, dt=1.0, ocv=3.75)
V_terminal = result["V_terminal"]
```

---

## 📈 Key Results

| Parameter | True Value | Fitted | Error |
|---|---|---|---|
| R0 | 25.0 mΩ | 24.9 mΩ | 0.4% |
| R1 | 12.0 mΩ | 12.1 mΩ | 0.8% |
| C1 | 3 500 F | 3 512 F | 0.3% |
| R2 | 8.0 mΩ | 8.1 mΩ | 1.2% |
| C2 | 8 000 F | 8 080 F | 1.0% |

Aging sweep (BOL → 80% SOH): R0 grows +8%, R1 grows +12%, R2 grows +15% per 10% SOH loss.

---

## 🔬 Key Engineering Insights

**R0 is the fast diagnostic:** An ohmic resistance increase of >20% from BOL is a strong signal of electrolyte degradation or poor tab contact. It can be measured in <1 ms with a current pulse — no EIS equipment needed.

**C1 and C2 decline with aging:** Double-layer capacitance and diffusion capacitance both decrease as active surface area shrinks. This is why aged cells have faster voltage transient response — less capacitive buffering.

**HPPC identifies all 5 parameters:** The time constants τ1 = R1·C1 and τ2 = R2·C2 separate the two RC processes in the time domain. Fitting HPPC avoids the need for a frequency-domain impedance analyser.

**ECM is the BMS standard:** Every production BMS from TI, NXP, Renesas, and Maxim runs an ECM-based voltage predictor. The model is run every 100 ms for pack voltage prediction and SOC error correction.

---

## 🏭 BMS & Characterisation Applications

- **Cell characterisation:** EIS fit gives complete electrical model from a 30-minute test
- **BMS voltage prediction:** State-space ECM runs in real-time for SOC correction
- **Pack design:** Simulate series/parallel configurations before hardware build
- **Aging diagnostics:** Track R0/R1 growth in fleet data to predict warranty returns

---

## 🛣️ Roadmap

- [ ] 3RC model (add Warburg element for low-frequency diffusion tail)
- [ ] Temperature-dependent parameter tables (Arrhenius R0(T))
- [ ] Kalman filter integration for online parameter identification
- [ ] Real EIS data loader (Gamry, BioLogic .mpt format)

---

## 👤 About

**Ashish Kumar** — Senior Process & Manufacturing Engineer
5+ years in Li-ion gigafactory (Northvolt) and thin-film solar (Midsummer CIGS)
Focus: Battery manufacturing, process optimization, data-driven quality systems

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/ashkumarr123)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/ashkumarr123)

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.

---

*Part of a battery engineering portfolio series — see also: [battery-cycling-analyzer](https://github.com/ashkumarr123/battery-cycling-analyzer), [p2d-electrochemical-simulation](https://github.com/ashkumarr123/p2d-electrochemical-simulation), [soc-estimator](https://github.com/ashkumarr123/soc-estimator)*
