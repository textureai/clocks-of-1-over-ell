# The Clocks of $1/\ell$: Prime-Side Artin $L$-Function Spectral Toolkit

A self-contained C99 and Python toolkit for computing prime-side explicit-formula spectra of Artin $L$-functions directly from the binary multiplicative orders $c(\ell) = \mathrm{ord}_\ell(2)$ (and base-$b$ cubic residue symbols) without invoking external $L$-function libraries.

---

## Scope and Motivation

Standard $L$-function packages (`lcalc`, PARI/GP, `Arb`) evaluate individual $L$-functions via the approximate functional equation (AFE). For certifying zeros of a known, moderate-conductor $L$-function to high precision, AFE is the right tool.

The **Clocks of $1/\ell$** toolkit evaluates the prime-side Weil explicit formula directly via a Gaussian-tapered FFT of prime-splitting coefficients. Because it requires only local prime data $a_\ell$ (no functional equation, root number, or root-finding loop), it is complementary to AFE in three specific regimes:

1. **Family-scale continuous 1-level density without individual zero-finding:**
   The multi-base C99 engine computes prime spectra for **200 pure cubic fields $\mathbb{Q}(b^{1/3})$ in 0.87 seconds** (or 1,000 fields in 8.3 seconds of C and 1.6 seconds of Python). **With the Weil baseline, you get the smoothed continuous 1-level density across the entire family without even having to locate individual zeros.**
2. **Independent completeness auditing of zero tables (missed-zero and Lehmer-pair radar):**
   Subtracting a candidate zero list (e.g. from LMFDB, `lcalc`, or PARI/GP) from the Weil-baselined comb $\mathcal{W}_U(t)$ leaves a residual normalized in single-zero units, flagging missed simple zeros ($\approx +1\times$), missed close Lehmer pairs ($\approx +2\times$), and spurious entries ($\approx -1\times$) together with their coordinates for local re-verification.
3. **Low-cost black-box pre-screening from raw prime coefficients:**
   Before a functional equation is known, the smoothed prime spectrum provides an inexpensive estimate of the conductor $\log N$, a check for negative anti-peaks (hidden poles), and a multi-$U$ central-height test distinguishing a genuine zero at $s = 1/2$ from a nearby off-zero pair.
   *Caveat:* Estimating $\log N$ to $\sim 0.6\text{--}6\%$ from the lower envelope of a smoothed prime sum is a cheap pre-screening heuristic, not comparable to computing certified zeros via the approximate functional equation. At fixed prime cutoff $X$, resolution is limited by the Gaussian kernel width $\mathrm{FWHM} \approx 3.33/U$, so prime-side sums cannot separate dense individual zeros once the mean spacing $2\pi/\log N$ falls below $\sim 2/U$.

---

## Summary of Tools

| Tool | What It Does | Key Empirical Results |
| :--- | :--- | :--- |
| **`src/clocks_engine.c`** | 16-thread C99 sieve with three modes: `base2` (all $5{,}761{,}454$ odd primes $< 10^8$, $c(\ell)$, multi-$\sigma$ grids, Hooley and Chebotarev race checkpoints, Gauss $x^2+27y^2$ check, Wieferich scan), `multibase` (200--1,000 pure cubic fields $\mathbb{Q}(b^{1/3})$ in one shared sieve), and `cyclic` (binary cyclic-code factor degrees and safe-prime statistics). | `base2 1e8` in ~2.4 s (0 Gauss mismatches across $2.88\times 10^6$ primes $\ell \equiv 1 \pmod 3$); `multibase 200` in 0.87 s (`multibase 1000` in 8.3 s); `cyclic 1e8` in 1.54 s. |
| **`tools/missed_zero_radar.py`**<br>*(Hybrid 1)* | **Weil-Baseline Missed-Zero and Lehmer-Pair Radar.** Audits any external candidate zero list by subtracting exact Gaussian peaks from $\mathcal{W}_U(t) = \mathrm{Re}\,F_{0.5}(t) + B(t)$, flagging missing simple zeros, missed close pairs, and spurious entries with their $t$-coordinates for targeted local root-finding. | Recovers deleted simple zeros ($+1.01\times$) and spurious entries ($-1.00\times$) in $L_3$; on the close $L_7$ doublet ($\gamma \approx 5.162, 5.379$), flags a fully omitted pair as a $+1.62\times$ multiplicity-2 spike and a merged single-peak mistake as a $+0.68\times$ missing zero. |
| **`tools/family_triage_scanner.py`**<br>*(Hybrid 2)* | **Family-Scale Katz--Sarnak 1-Level Density and Anomaly Triage.** Computes the continuous 1-level density across pure cubic fields $\mathbb{Q}(b^{1/3})$ via the Weil baseline without peak picking, tests symplectic ($USp$) vs. orthogonal ($SO(\mathrm{even})$) symmetry, and ranks low-zero outliers for selective high-precision follow-up. | Across 200 fields (0.87 s in C; 177 with $N_b \ge 10^4$), Weil zero-count ratio is $0.9899 \pm 0.0273$ and $\widehat{W}_{\mathrm{emp}}(0) = 0.286 \pm 0.040$ rejects $SO(\mathrm{even})$ ($1.823$) at $38\sigma$. Scaling to 1,000 fields (8.3 s C + 1.6 s Python; 977 with $N_b \ge 10^4$) gives count ratio $0.9929 \pm 0.0206$ and rejects $SO(\mathrm{even})$ at $73\sigma$, flagging outliers down to $x_1 = 0.163$. |
| **`tools/faddeeva_superres.py`**<br>*(Application 1)* | **Guard-Banded Joint Multi-$\sigma$ Faddeeva/Voigt Fitter.** Fits complex spectra jointly across truncation-safe vertical lines $\sigma \in \{0.5, 0.6, 0.7\}$ with variable-projected backgrounds. Includes both an Artin $L$-function mode (validated with planted off-line controls) and a general `fit_damped_sinusoids()` API for decaying-sinusoid spectroscopy (NMR FID, Voigt line shapes). | **Planted controls inside crowded $L_5$ ($\gamma_0 = 6.38$, $\sigma \ge 0.5$ only):** $\beta_0 \in \{0.45, 0.50, 0.52, 0.55, 0.60\}$ recovered to within $0.005$ ($\hat{\beta} = 0.4547, 0.5022, 0.5215, 0.5506, 0.5999$). **Unperturbed truncated explicit-formula fits** (not certified zeros): consistent with $\beta = 1/2$ to within $0.016$ on $L_5$ (12 zeros, $\bar{\beta} = 0.4987 \pm 0.0087$) and within $0.033$ on $L_7$ (10 zeros, $0.011$ on the 8 simple zeros, resolving the $5.162/5.379$ doublet with $-38.6\%$ RMS). |
| **`tools/blackbox_conductor_rank.py`**<br>*(Hybrid 3)* | **Black-Box Conductor, Hidden-Pole, and Analytic-Rank Pre-Screener.** Uses raw prime coefficients $a_\ell$ alone to estimate $\log N$ (and $2r_C$ on well-resolved spectra) from the lower envelope of $\mathrm{Re}\,F_{0.5}(t)$, scan $\mathcal{W}_U(t)$ for negative pole craters, and separate central zeros at $s = 1/2$ from near-zero pairs via multi-$U$ scaling. | Known-degree lower-envelope conductor estimate agrees with $\log N$ to within $0.6\text{--}6.6\%$ across $L_3, L_4^{\mathrm{new}}, L_6^{\mathrm{new}}, L_5, L_7, L_9^{\mathrm{new}}, L_{11}$ ($N = 108$ to $2.92 \times 10^{14}$). Cleanly flags an injected pole ($-0.36\,H_1$ vs. $-0.03\,H_1$) and separates planted rank 2 from a $\gamma = 0.22$ near-zero impostor. |
| **`tools/hooley_races_and_crypto.py`**<br>*(Application 5)* | **Hooley Spectral Decomposition, Chebotarev 3-Way Prime Races, Binary Cyclic-Code Statistics, and Wieferich Audit.** Decomposes $N_2(x) - A\mathrm{Li}(x)$ into clock-extracted zero sums, tests Chebotarev bias hierarchies in $\mathbb{Q}(2^{1/p})$, checks $x^\ell - 1 \bmod 2$ factor-degree counts, and verifies Wieferich primes. | Hooley zero-sum reconstruction $r = +0.695$ ($R^2 = 0.476$), including the opposite-sign $L_6^{\mathrm{new}} = L_2 \otimes L_3$ channel (OLS $-0.117$ vs. theory $-0.150$). Chebotarev races $r = 0.917\text{--}0.954$. Over $5.76\times 10^6$ odd primes $< 10^8$, primitive-root density ($0.37399 \pm 0.00020$ vs. $A = 0.37396$), 2-factor binary QR-code density ($0.28047 \pm 0.00019$ vs. $\frac{3}{4}A = 0.28047$), and safe-prime base-2 generator fraction ($0.4997 \pm 0.0010$ vs. $0.5000$) all agree with theory well within one standard error. |

---

## Hybrid Workflows with Classical AFE Solvers

1. **Zero-Table Auditing (`tools/missed_zero_radar.py`):** Run an AFE solver to generate a candidate zero table, then evaluate $\mathcal{W}_U(t)$ minus the candidate Gaussians in milliseconds to flag any missed simple zero or close Lehmer pair for targeted local verification.
2. **Family-Scale Triage (`tools/family_triage_scanner.py`):** Sweep hundreds or thousands of fields in seconds with `clocks_engine multibase` to compute the continuous Katz--Sarnak 1-level density for the family and prioritize the small tail of low-zero outliers for AFE computation.
3. **Unknown-Conductor Pre-Screening (`tools/blackbox_conductor_rank.py`):** Given raw $a_\ell$ from a candidate Galois representation or motive, obtain a rough conductor estimate, check for poles, and test central vanishing order before investing in exact functional-equation construction.

---

## Quickstart

### Prerequisites
- A C99 compiler (`cc`, `clang`, or `gcc`) with pthreads
- Python 3.9+ with `numpy`, `scipy`, and `matplotlib`:
  ```bash
  pip install -r requirements.txt
  ```

### Build, Generate Data, Run All Tools, and Test
```bash
make all
```
For the faster 200-field (0.87 s) multi-base sweep:
```bash
make data-200 && make run-all && make test
```

### Running Individual Modes and Tools
```bash
make build

./bin/clocks_engine base2 100000000      # ~2.4s: 5.76M odd primes < 10^8
./bin/clocks_engine multibase 200        # ~0.9s: 200 pure cubic fields Q(b^{1/3})
./bin/clocks_engine multibase 1000       # ~8.3s: 1,000 pure cubic fields Q(b^{1/3})
./bin/clocks_engine cyclic 100000000     # ~1.5s: binary cyclic-code & safe-prime scan

python3 tools/missed_zero_radar.py
python3 tools/family_triage_scanner.py
python3 tools/faddeeva_superres.py
python3 tools/blackbox_conductor_rank.py
python3 tools/hooley_races_and_crypto.py
python3 tests/test_suite.py
```

---

## Repository Layout

```text
clocks-of-1-over-ell/
├── README.md                          # Overview, tool summaries, caveats, and usage
├── Makefile                           # Build, data generation, run-all, and test targets
├── requirements.txt                   # Python dependencies (numpy, scipy, matplotlib)
├── src/
│   └── clocks_engine.c                # 16-thread C99 binary-clock, multi-base, and cyclic engine
├── tools/
│   ├── core_spectra.py                # Shared FFT, Faddeeva kernel, Weil baseline, and RvM utilities
│   ├── missed_zero_radar.py           # Hybrid 1: Weil-baseline missed-zero and Lehmer-pair radar
│   ├── family_triage_scanner.py       # Hybrid 2: Cubic-field Katz-Sarnak 1-level density and triage
│   ├── faddeeva_superres.py           # Application 1: Joint multi-sigma Faddeeva/Voigt fitter
│   ├── blackbox_conductor_rank.py     # Hybrid 3: Black-box conductor, pole, and rank pre-screener
│   └── hooley_races_and_crypto.py     # Application 5: Hooley decomposition, races, cyclic codes, Wieferich
├── tests/
│   └── test_suite.py                  # Automated verification suite across all 5 tools
├── results/                           # Verified JSON outputs from the 5 tools
└── papers/
    ├── clocks_of_1_over_ell.tex       # Main paper: "The Clocks of 1/l"
    ├── clocks_of_1_over_ell.pdf
    ├── clocks_applications.tex        # Companion paper: "Five Spectral Applications of the Clocks of 1/l"
    ├── clocks_applications.pdf
    └── figures/
        ├── clocks_fig1_spectrum_n5.pdf
        ├── clocks_fig2_beta_fits.pdf
        ├── apps_fig1_l5_l7_joint_fits.pdf
        ├── apps_fig2_hooley_and_races.pdf
        ├── apps_fig3_katz_sarnak_200.pdf
        └── apps_fig4_conductor_wall.pdf
```

---

## Papers

Both papers and their vector figures are included in `papers/`:

- **`papers/clocks_of_1_over_ell.pdf`**: *Clocks of $1/\ell$: hearing the zeros of a family of Artin $L$-functions in repeating binary fractions* (A. D'Onofrio, 2026). Introduces the binary-clock construction, the Gauss $x^2+27y^2$ correspondence, and multi-$\sigma$ Faddeeva real-part fitting; explains why recent conditional ERH results for totally real and CM fields (`AxiomMath/erh-totally-real`) do not cover the non-abelian Kummer characters $\psi_p$ on $\mathbb{Q}(\zeta_p)$.
- **`papers/clocks_applications.pdf`**: *Five Spectral Applications of the Clocks of $1/\ell$*. Scales the clock engine to $X = 10^8$, validates joint multi-$\sigma$ Faddeeva fits on $L_5$ and $L_7$ with planted off-line controls (without $\sigma < 1/2$), analyzes the Hooley primitive-root decomposition and Chebotarev prime races, measures the continuous Weil 1-level density across pure cubic fields confirming symplectic ($USp$) repulsion (consistent with Yang and Cho--Kim), and evaluates high-conductor prime-side spectra through $L_{11}$.
