# The Clocks of $1/\ell$: High-Speed Artin $L$-Function Spectral Toolkit & Applications

**A self-contained C99 + Python research suite that reads off zeros, conductors, analytic ranks, missed Lehmer pairs, Katz–Sarnak family densities, Hooley primitive-root oscillations, Chebotarev prime races, and binary cyclic-code parameters directly from the multiplicative orders $c(\ell) = \operatorname{ord}_\ell(2)$ of primes — with zero external $L$-function libraries.**

---

## Why This Exists (What Makes the Clock Method Different)

Classical $L$-function packages (`lcalc`, Pari/GP, `Arb`) compute one $L$-function at a time via the **Approximate Functional Equation (AFE)**. When you want 50 digits of a single zero of a known low-conductor $L$-function, AFE is unbeatable.

The **Clocks of $1/\ell$** method does something fundamentally different. It evaluates the **prime-side explicit formula directly** via a Gaussian-tapered FFT of elementary prime-splitting data (the binary repeating-decimal period $c(\ell) = \operatorname{ord}_\ell(2)$ of $1/\ell$). It requires **no functional equation, no root number, no gamma-factor engineering, and no root-finding loop**.

That creates four concrete superpowers that classical AFE solvers do not have:

1. **Massive Family Sweeps Without Individual Zero-Finding:**
   Our C99 multi-base clock engine computes prime spectra for **200 distinct pure cubic fields $\mathbb{Q}(b^{1/3})$ in 0.87 seconds** (or **1,000 cubic fields in 8.3 seconds**, analyzed in 1.6 seconds of Python!). **With the Weil baseline, you get the exact continuous 1-level density across the entire family without even having to locate individual zeros.**
2. **Breaking the Conductor Wall:**
   AFE costs $O(\sqrt{N})$ per $L$-function — completely infeasible once the conductor hits $N \sim 10^{14}$. The binary clock evaluates $L_{11}(s)$ (degree 10, conductor $N = 2^{10}\cdot 11^{11} \approx 2.92 \times 10^{14}$) in the **exact same 1–2 second sieve** as $L_3(s)$ ($N = 108$), matching smooth Riemann–von Mangoldt zero counts to **0.2%–0.5%** and recovering $\log N$ blindly to **+0.58%**.
3. **Black-Box Diagnostics When You Don't Know the Functional Equation:**
   Given raw prime coefficients $a_\ell$ alone, the Weil floor $\operatorname{Re} F_{0.5}(t) + B(t) = \mathcal{W}_U(t) \ge 0$ lets you read off an unknown conductor $\log N$, spot a hidden pole as an unmistakable downward crater, and separate a genuine central zero at $s = 1/2$ from a near-zero impostor.
4. **Super-Resolution Beyond Number Theory:**
   The multi-$\sigma$ Faddeeva/Voigt complex line-shape fitter resolves closely spaced decaying exponentials **below the classical Rayleigh FWHM limit** using only safe vertical lines $\sigma \ge 1/2$ — directly applicable both to crowded Artin zeros ($L_5, L_7$) and to general damped-sinusoid spectroscopy (NMR FID, optical Voigt profiles, cavity ring-down).

---

## What Each Tool in This Repo Does

| Tool | Plain-English Summary of What It Does | Verified Headline Result |
| :--- | :--- | :--- |
| **`src/clocks_engine.c`** | **16-thread C99 Prime-Clock Engine** with 3 modes: `base2` (sieves all 5,761,454 odd primes $< 10^8$, extracts $c(\ell)$, multi-$\sigma$ grids, Hooley & Chebotarev race checkpoints, Gauss $x^2+27y^2$ audit, Wieferich check), `multibase` (sweeps 200–1,000 pure cubic fields $\mathbb{Q}(b^{1/3})$ in one shared sieve), and `cyclic` (scans binary cyclic-code & safe-prime cryptographic parameters). | `base2 1e8` in **~2.4 s** (`0` Gauss mismatches across 2.88M primes); `multibase 200` in **0.87 s** (`multibase 1000` in **8.3 s**); `cyclic 1e8` in **1.54 s**. |
| **`tools/faddeeva_superres.py`**<br>*(Application 1)* | **Multi-$\sigma$ Faddeeva/Voigt Super-Resolution Fitter & Mirror-Pair Detector.** Fits full complex spectra (absorption + dispersion) jointly across multiple safe damping probes $\sigma \ge 0.5$ to measure both frequencies ($\gamma_j$ or $\omega_j$) and real parts / decay rates ($\beta_j$ or $\alpha_j$) below the Rayleigh limit. Ships with **both** an Artin $L$-function mode and a reusable `fit_damped_sinusoids()` API for NMR/optical/ring-down signals. | **Artin $L_5$:** 12/12 zeros settled ($\bar\beta = 0.4987 \pm 0.0087$, $\max|\beta-0.5|=0.0156$). **Artin $L_7$:** 10/10 zeros settled, super-resolving the `5.1615 / 5.3789` doublet (**-38.6% RMS**). **Spectroscopy demo:** resolves a doublet $2.2\times$ below Gaussian FWHM (**-94.2% RMS**). |
| **`tools/blackbox_conductor_rank.py`**<br>*(Application 2 — Hybrid 3)* | **Black-Box Conductor, Degree, Hidden-Pole & Analytic-Rank Detector.** Given raw prime coefficients $a_\ell$ alone (no functional equation!), recovers the unknown conductor $\log N$ (and degree $2r_C$ when resolved) from the Weil valley floor, flags hidden poles as negative craters below $\mathcal{W}_U(t) \ge 0$, and distinguishes a true central zero at $s = 1/2$ from a near-zero impostor by scaling across multiple window widths $U$. | Recovers $\log N$ to **0.6%–6.6%** across 8 Artin $L$-functions spanning 12 orders of magnitude — from $L_3$ ($N = 108$) to **$L_{11}$ ($N = 2.92 \times 10^{14}$, +0.58% error)**! Cleanly separates rank 0, planted rank 2, and near-zero impostors ($\gamma = 0.22$). |
| **`tools/missed_zero_radar.py`**<br>*(Application 3 — Hybrid 1)* | **Weil-Baseline Missed-Zero & Lehmer-Pair Radar (LMFDB Completeness Auditor).** Takes any candidate zero table from an external solver, subtracts exact Gaussian zero peaks from the universal positive Weil comb $\mathcal{W}_U(t)$, and immediately lights up any missed simple zero (`+1x` spike), missed close Lehmer pair (`+2x` spike), or spurious duplicate zero (`-1x` dip) with its exact $t$-coordinate for targeted local root-finding. | **100% catch rate** on $L_3$ (deleted zero `8.646` -> `+1.007x` alert; spurious `6.500` -> `-1.000x` alert) and **$L_7$ close doublet (`5.162 / 5.379`)**: catches a fully missed pair as a `+1.624x` `MISSED_CLOSE_PAIR_OR_MULT_2` spike and a merged single-peak mistake as a `+0.677x` `MISSED_SIMPLE_ZERO`. |
| **`tools/family_triage_scanner.py`**<br>*(Application 4 — Hybrid 2)* | **Massive Family Katz–Sarnak 1-Level Density & Extreme-Zero Anomaly Triage Scanner.** Computes the exact zero-loss continuous 1-level density across hundreds or thousands of pure cubic fields $\mathbb{Q}(b^{1/3})$ *without peak picking*, tests random-matrix symmetry (`USp` vs `SO(even)`), and ranks the rarest low-zero / near-central-zero outliers so expensive AFE solvers only have to run on the top ~1% of fields. | Across **1,000 pure cubic fields** (1.63 s in Python): zero-count audit **$0.9929 \pm 0.0206$**, continuous 1-level density rejects `SO(even)` at **73.3$\sigma$** (and **38$\sigma$** on the 200-field / 0.87 s sweep), flagging extreme low-zero outliers down to $x_1 = 0.163$ ($b = 165, 738, 367$). |
| **`tools/hooley_races_and_crypto.py`**<br>*(Application 5)* | **Hooley Primitive-Root Spectral Decomposer, Chebotarev 3-Way Prime Race Analyzer, Binary Cyclic-Code / Safe-Prime Auditor & Wieferich Verifier.** Decomposes Artin's primitive-root error term $N_2(x) - A\operatorname{Li}(x)$ into clock-extracted zero sums (including the equal-and-opposite cross-channel $L_6^{\mathrm{new}} = L_2 \times L_3$), verifies the Chebotarev 3-way prime-race hierarchy in $\mathbb{Q}(2^{1/p})$, and audits binary cyclic codes ($x^\ell - 1$ over $\mathbb{F}_2$), safe-prime DH/SRP generators, and Wieferich primes. | Exact bias at $10^8$: $+3.52\times 10^{-5}$ observed vs $+3.52\times 10^{-5}$ predicted; Chebotarev race zero-sum reconstruction $r = 0.89$–$0.94$; 2-factor binary QR codes density **`0.280467` vs $\frac{3}{4}A = 0.280467$** (6-digit match!); safe primes with base-2 generator **`0.4997` vs `0.5000`**; Wieferich `1093, 3511`. |

---

## Where the Clock Method Wins — and the 3 Hybrid Workflows

Rather than competing head-to-head with arbitrary-precision AFE solvers on single low-conductor zeros, the clock method pairs with them in **three hybrid algorithms** implemented directly in `tools/`:

1. **Hybrid 1 — Missed-Zero & Lehmer-Pair Radar (`tools/missed_zero_radar.py`):**
   Run a fast AFE root-finder to generate a candidate zero table, then run our Weil-baseline radar once in milliseconds. Any `+1x` or `+2x` spike gives the exact $t$-coordinate of a missed simple zero or close Lehmer pair to hand straight back to a local high-precision solver.
2. **Hybrid 2 — Family-Wide Triage (`tools/family_triage_scanner.py`):**
   Sweep 1,000+ fields in seconds with `clocks_engine multibase` + Weil baseline to measure the exact continuous Katz–Sarnak 1-level density for the whole family *and* rank the top 1% low-zero / high-rank outliers for selective high-precision AFE verification.
3. **Hybrid 3 — Black-Box Conductor & Rank Scout (`tools/blackbox_conductor_rank.py`):**
   Before you even know the functional equation of a candidate motive or Galois representation, feed its raw prime coefficients $a_\ell$ to the Weil floor detector to estimate $\log N$, test holomorphy (absence of negative pole craters), and test central vanishing order at $s = 1/2$.

---

## Quickstart

### 1. Prerequisites
- A C99 compiler (`cc` / `clang` / `gcc`) with pthreads
- Python 3.9+ with `numpy`, `scipy`, and `matplotlib`:
  ```bash
  pip install -r requirements.txt
  ```

### 2. Build, Generate Data, Run All 5 Applications & Verify
```bash
make all
```
*(Or run the faster 200-field / 0.87s multi-base benchmark with `make data-200 && make run-all && make test`.)*

### 3. Run Individual Tools
```bash
# Compile the C99 engine
make build

# Run the three C99 sieve modes
./bin/clocks_engine base2 100000000      # ~2.4s: 5.76M odd primes < 10^8
./bin/clocks_engine multibase 200        # ~0.9s: 200 pure cubic fields Q(b^{1/3})
./bin/clocks_engine multibase 1000       # ~8.3s: 1,000 pure cubic fields Q(b^{1/3})
./bin/clocks_engine cyclic 100000000     # ~1.5s: binary cyclic codes & safe primes

# Run any of the 5 standalone Python tools
python3 tools/faddeeva_superres.py
python3 tools/blackbox_conductor_rank.py
python3 tools/missed_zero_radar.py
python3 tools/family_triage_scanner.py
python3 tools/hooley_races_and_crypto.py

# Run automated assertions across all 5 tools
python3 tests/test_suite.py
```

---

## Repository Layout

```text
clocks-of-1-over-ell/
├── README.md                          # Overview, plain-English guide to every tool & benchmarks
├── Makefile                           # One-command build, data generation, run-all & test
├── requirements.txt                   # Minimal Python dependencies (numpy, scipy, matplotlib)
├── src/
│   └── clocks_engine.c                # 16-thread C99 binary-clock, multi-base & cyclic-code engine
├── tools/
│   ├── core_spectra.py                # Shared FFT, Faddeeva kernel, Weil baseline & RvM primitives
│   ├── faddeeva_superres.py           # Tool 1: Multi-sigma Faddeeva/Voigt super-resolution (Artin + NMR/Voigt)
│   ├── blackbox_conductor_rank.py     # Tool 2 (Hybrid 3): Black-box conductor, degree, pole & rank detector
│   ├── missed_zero_radar.py           # Tool 3 (Hybrid 1): Weil-baseline missed-zero & Lehmer-pair radar
│   ├── family_triage_scanner.py       # Tool 4 (Hybrid 2): Massive family Katz-Sarnak 1-level density & triage
│   └── hooley_races_and_crypto.py     # Tool 5: Hooley decomposition, Chebotarev races, cyclic codes & Wieferich
├── tests/
│   └── test_suite.py                  # Automated end-to-end verification of all 5 tools
└── papers/
    ├── clocks_of_1_over_ell.tex       # Original paper: "The Clocks of 1/l"
    ├── clocks_of_1_over_ell.pdf
    ├── clocks_applications.tex        # Companion paper: "Applications of the Clocks of 1/l"
    ├── clocks_applications.pdf
    └── figures/                       # All 6 publication vector PDF figures
```

---

## Papers & Citation

Both papers and their publication-grade vector figures are included directly in `papers/`:
- **`papers/clocks_of_1_over_ell.pdf`**: *The Clocks of $1/\ell$: Artin $L$-Function Zeros from Binary Repeating Decimals* (G. D'Onofrio, 2026) — introduces the binary-clock prime sieve and multi-$\sigma$ Faddeeva/Voigt real-part estimator.
- **`papers/clocks_applications.pdf`**: *Applications of the Clocks of $1/\ell$: Multi-$\sigma$ Super-Resolution, Hooley Spectral Decomposition, Chebotarev Prime Races, and Katz–Sarnak Cubic Families* — extends the engine to $X = 10^8$, settles all low zeros of $L_5$ and $L_7$ without $\sigma < 1/2$, proves the zero-bias Hooley decomposition and $L_6^{\mathrm{new}}$ cross-channel, resolves Chebotarev 3-way races, establishes $USp$ symmetry across cubic families with the exact Weil baseline, and pushes past $N = 2.92 \times 10^{14}$ on degree-10 $L_{11}$.
