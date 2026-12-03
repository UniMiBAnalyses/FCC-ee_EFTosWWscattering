# FCC-ee EFT Studies — W⁺W⁻ Scattering

Analysis of W boson pair production at FCC-ee (√s = 162 GeV), comparing Standard Model and SMEFT predictions. Produces Wilson coefficient fits, likelihood scans with 1σ/2σ intervals, SM-vs-SMEFT histograms, and statistical tests (Kolmogorov–Smirnov, Wasserstein).

## Files

| File | Purpose |
|---|---|
| `plot_totale_norm.py` | Normalized SM vs SMEFT histograms (interference, quadratic, total) |
| `plot.py` | SM vs SMEFT histograms + KS test and Wasserstein distance, text report |
| `likelihood.py` | NLL scan over Wilson coefficient `c_w`, best fit + 1σ/2σ intervals |

## Observables

Δη, Δφ, Δθ, p_x, p_y, p_z (W⁺/W⁻), p_T (W⁺/W⁻), missing energy.

## Requirements

Python ≥ 3.8 with `uproot`, `awkward`, `numpy`, `scipy`, `matplotlib`, and **PyROOT** (ROOT must be sourced).

```bash
pip install uproot awkward numpy scipy matplotlib
```

## Usage
## Usage

### 01 — Normalized comparison

```bash
python3 plot_totale_norm.py \
    file_sm.root \
    file_smeft_int.root \
    file_smeft_quad.root \
    file_smeft.root \
    output_dir/
```

### 02 — SM vs SMEFT with statistical tests

```bash
python3 plot.py \
    file_sm.root \
    file_smeft.root \
    report.txt \
    output_dir/ \
    kind_event
```

`kind_event` selects the energy/luminosity scenario (it also sets `sqrt_s = kind_event * 2` GeV):

| `kind_event` | √s | Luminosity |
|---|---|---|
| `81` | 162 GeV | 20 ab⁻¹ |
| `120` | 240 GeV | 10.8 ab⁻¹ |
| `175` | 350 GeV | 3.1 ab⁻¹ |

Any other value raises an error.

### 03 — Likelihood scan

```bash
python3 likelihood.py \
    file_sm.root \
    file_smeft_pos.root \
    file_smeft_neg.root \
    results.txt \
    output_dir/
```
## Conventions

- Input: ROOT tree `Events` with `Weight_weight`, `LHEPart_pdgId`, `LHEPart_px/py/pz/eta/phi/theta/pt`.
- W⁺ = pdgId 24, W⁻ = pdgId −24 (last entry per event).
- Missing energy = sum of neutrino energies (|pdgId| = 12, 14, 16).
- SMEFT samples at c = ±10; linear and quadratic terms extracted via `solve_sistem`.
- 30 bins, range from combined SM+SMEFT min/max.
- Luminosity by `kind_event`: 81 → 20 ab⁻¹, 120 → 10.8 ab⁻¹, 175 → 3.1 ab⁻¹.
