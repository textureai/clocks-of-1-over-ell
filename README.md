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
| **`tools/missed_zero_radar.py`**<br>*(Hybrid 1)* | **Weil-Baseline Missed-Zero, Displacement, and Lehmer-Pair Radar.** Audits external candidate zero tables against the Gaussian-convolved Weil baseline using matched residual mass integration (eliminating band-edge bias), flagging missed simple zeros ($\approx +1\times$), missed close pairs ($\approx +2\times$), spurious/duplicate entries ($\approx -1\times$), and displaced ordinates via adjacent opposite-sign dipoles (`DISPLACED_ZERO_REFINE_ORDINATE`). | Audited against independent Lavrik AFE zeros on $L_3$: clean table gives matched mass deficit $+0.0000$; deletion recovers $+1.006\times$, spurious entry $-1.006\times$, and $+0.14$ displacement is flagged as a single dipole (estimated shift $0.135$). On the close $L_7$ doublet ($\gamma \approx 5.162, 5.379$), flags a fully omitted pair as $+1.62\times$ (count 2) and a merged single-peak mistake as $+0.68\times$ (count 1). |
| **`tools/family_triage_scanner.py`**<br>*(Hybrid 2)* | **Family-Scale Katz--Sarnak 1-Level Density and Anomaly Triage.** Computes the continuous 1-level density across pure cubic fields $\mathbb{Q}(b^{1/3})$ using the convolved digamma baseline, full prime powers $p^m \le X$, exact Type I ramified $p=3$ Euler factors, and closed-form per-field theoretical averaging across composition splits. | Across 1,000 fields (977 with $N_b \ge 10^4$), Weil zero-count ratio is $0.9905 \pm 0.0213$ and $\widehat{W}_{\mathrm{emp}}(0) = 0.2948 \pm 0.0172$ matches per-field averaged $USp$ theory ($0.2785$, $z = +0.95\sigma$) while rejecting $SO(\mathrm{even})$ ($1.7215$) at $83.1\sigma$. Symmetry separation holds across every composition split (Type I/II and lower/upper conductor halves, $49.6\text{--}95.7\sigma$), and exposes the finite-$N$ Type I ramified $p=3$ repulsion term. |
| **`tools/faddeeva_superres.py`**<br>*(Application 1)* | **Guard-Banded Joint Multi-$\sigma$ Faddeeva/Voigt Fitter.** Fits complex spectra jointly across truncation-safe vertical lines $\sigma \in \{0.5, 0.6, 0.7\}$ with variable-projected backgrounds. Includes both an Artin $L$-function mode (validated with planted off-line controls) and a general `fit_damped_sinusoids()` API for decaying-sinusoid spectroscopy (NMR FID, Voigt line shapes). | **Planted controls inside crowded $L_5$ ($\gamma_0 = 6.38$, $\sigma \ge 0.5$ only):** $\beta_0 \in \{0.45, 0.50, 0.52, 0.55, 0.60\}$ recovered to within $0.005$ ($\hat{\beta} = 0.4547, 0.5022, 0.5215, 0.5506, 0.5999$). **Unperturbed truncated explicit-formula fits** (not certified zeros): consistent with $\beta = 1/2$ to within $0.016$ on $L_5$ (12 zeros, $\bar{\beta} = 0.4987 \pm 0.0087$) and within $0.033$ on $L_7$ (10 zeros, $0.011$ on the 8 simple zeros, resolving the $5.162/5.379$ doublet with $-38.6\%$ RMS). |
| **`tools/blackbox_conductor_rank.py`**<br>*(Hybrid 3)* | **Black-Box Conductor, Hidden-Pole, and Analytic-Rank Pre-Screener.** Uses raw prime coefficients $a_\ell$ alone to estimate $\log N$ (and $2r_C$ on well-resolved spectra) from the lower envelope of $\mathrm{Re}\,F_{0.5}(t)$, scan $\mathcal{W}_U(t)$ for negative pole craters, and separate central zeros at $s = 1/2$ from near-zero pairs via multi-$U$ scaling. | Known-degree lower-envelope conductor estimate agrees with $\log N$ to within $0.6\text{--}6.6\%$ across $L_3, L_4^{\mathrm{new}}, L_6^{\mathrm{new}}, L_5, L_7, L_9^{\mathrm{new}}, L_{11}$ ($N = 108$ to $2.92 \times 10^{14}$). Cleanly flags an injected pole ($-0.36\,H_1$ vs. $-0.03\,H_1$) and separates planted rank 2 from a $\gamma = 0.22$ near-zero impostor. |
| **`tools/hooley_races_and_crypto.py`**<br>*(Application 5)* | **Hooley Spectral Decomposition, Chebotarev 3-Way Prime Races, Binary Cyclic-Code Statistics, and Wieferich Audit.** Decomposes $N_2(x) - A\mathrm{Li}(x)$ into clock-extracted zero sums, tests Chebotarev bias hierarchies in $\mathbb{Q}(2^{1/p})$, checks $x^\ell - 1 \bmod 2$ factor-degree counts, and verifies Wieferich primes. | Hooley zero-sum reconstruction $r = +0.695$ ($R^2 = 0.476$), including the opposite-sign $L_6^{\mathrm{new}} = L_2 \otimes L_3$ channel (OLS $-0.117$ vs. theory $-0.150$). Chebotarev races $r = 0.917\text{--}0.954$. Over $5.76\times 10^6$ odd primes $< 10^8$, primitive-root density ($0.37399 \pm 0.00020$ vs. $A = 0.37396$), 2-factor binary QR-code density ($0.28047 \pm 0.00019$ vs. $\frac{3}{4}A = 0.28047$), and safe-prime base-2 generator fraction ($0.4997 \pm 0.0010$ vs. $0.5000$) all agree with theory well within one standard error. |

---

## Controlled Experiments and Independent Benchmarks

To evaluate the prime-side explicit formula against independently computed numerical zeros without circularity, `tools/lavrik_afe.py` implements a self-contained vectorized Lavrik incomplete-Gamma approximate functional equation (AFE) solver for pure cubic Artin $L$-functions $L_{3,b}(s)$ (with adaptive local-extremum subdivision to prevent stepping over close pairs, plus an independent argument-principle contour zero-count check `argument_principle_zero_count` verified on 452/452 benchmark field intervals). It powers seven controlled benchmark studies:

| Experiment Script | Research Question | Key Quantitative Findings |
| :--- | :--- | :--- |
| **`tools/equal_conductor_pairs.py`** | **Equal-Conductor Controlled Experiment.** Subtract spectra of distinct pure cubic fields with identical conductor $N_b$ and archimedean factor (so the baseline cancels algebraically), starting with $K_6 = \mathbb{Q}(6^{1/3})$ vs. $K_{12} = \mathbb{Q}(12^{1/3})$ ($N = 972$), and census all 204 equal-conductor pairs in the 1,000-field family. | On $K_6$ vs. $K_{12}$, the prime-clock difference matches independent AFE zero differences to $r = 0.999878$ ($\mathrm{RMS} = 0.0078\,H_1$). At $U = 5.8$, $p = 7$ ($a_6 = +2, a_{12} = -1$) has signed projection share $25.24\%$ ($r = 0.491$), while $p \le 100$ gives $L^2\ R^2 = 67.5\%$ and $p \le 1000$ gives $89.5\%$. Across all **204 equal-conductor pairs** (117 multiplets), the first 5 distinguishing primes explain a median $L^2\ R^2 = 54.2\%$ against the full prime spectrum (and $49.0\%$ directly against independent AFE zeros across all 70 pairs with $N \le 500{,}000$). |
| **`tools/type1_type2_p3_shape_test.py`** | **Zero-Free-Parameter $C_3(t)$ Shape & $1/\log N$ Scaling Test.** Tests whether the ramified $p = 3$ Euler factor predicts the full $t$-dependent Type I minus Type II waveform reconstructed from independent AFE zeros (75 conductor-matched pairs, 150/150 argument-principle verified) and its $1/\log N$ decay across 4 conductor bands at fixed unfolded width $\sigma_x = 0.25$. | Away from $t = 0$, zero-free-parameter $C_3(t)/(\pi\rho_b)$ predicts the independent AFE rebound peak at $t = \pi/\log 3$ ($+0.099 \pm 0.069$ vs. $+0.078$, $+0.32\sigma$) and second trough at $t = 2\pi/\log 3$ ($-0.232 \pm 0.062$ vs. $-0.220$, $-0.20\sigma$; full waveform $r = 0.757$, $R^2 = 0.564$). At $t = 0$ for $N < 10^6$, Weil positivity ($\widehat{W} \ge 0$) forces $82.8\%$ of the observed compensation ($0.3367$ of $0.4067$, leaving $\widehat{W}_{\mathrm{I}}(0) = 0.0700$), which relaxes into agreement with $C_3(0)$ in the upper conductor bands ($N > 10^6$, $-0.13\sigma$ and $+0.89\sigma$). |
| **`tools/baseline_and_edge_refinements.py`** | **Exact Baseline, Band-Edge Mass, Higher Prime Powers, and Ramified $p = 3$.** Quantifies Gaussian-convolved vs. pointwise digamma baseline, matched residual mass integration at band boundaries, prime powers $m \ge 5$, and the field-specific Type I ramified $p = 3$ Euler factor ($a(3^m) = +1$). | Convolving the digamma baseline adds $+0.115\,H_1$ ($r_C = 1, U = 4.5$) at $t = 0$, removing the negative small-$U$ offset on rank-0 $L_5$ ($[-0.18, -0.06, 0.00] \to [+0.05, +0.06, +0.07]$). Matched residual integration removes the $\pm 0.50$ boundary bias to $-0.0017$ (complete) and $+0.9983$ (1 deletion). Ramified $p = 3$ shifts each of 232 Type I fields by $-0.1815\,H_1$, bringing $\widehat{W}_{\mathrm{emp}}(0)$ from $0.4048$ to $0.2948 \pm 0.0172$ (within $0.95\sigma$ of per-field $USp = 0.2785$; top-50 stability: $49/50$ stay from $p=3$ alone, $48/50$ cumulative from original). |
| **`tools/blind_auditor_benchmark.py`** | **Independent Blind Zero-Table Auditor Benchmark.** Evaluates `missed_zero_radar.py` on independent AFE zero lists across **24 held-out cubic fields** ($N \in [108, 59{,}643]$, 24/24 argument-principle verified, 320 zeros) across four edit classes and four prime cutoffs $X \in \{5\times 10^3, 5\times 10^4, 5\times 10^5, 5\times 10^6\}$. | **Clean FAR = 0.00%** (0 false alarms across all 313--320 zeros at every cutoff). **Deletion recall = 100.0%** (72/72), **duplication recall = 97.2--100.0%**, and **close-pair merge recall = 100.0%** across all four spacing bins (including tight pairs $\Delta\gamma < 0.25$). **Displacement dipole recall** traces a sharp resolution cliff at $\delta \approx 0.6/U$ ($\delta = 0.18$ at $X = 5\times 10^3$; $\delta = 0.12$ at $X = 5\times 10^4$; $\delta = 0.08$ at $X = 5\times 10^6$). |
| **`tools/solver_budget_study.py`** & **`tools/crossed_X_U_triage_study.py`** | **Solver-Budget & Crossed $X \times U$ Decomposition Studies.** Separates finite-prime loss (Prime$(X,U)$ vs. AFE$(U)$) from smoothing-width loss (AFE$(U)$ vs. true $x_1$) across both the initial 250-field pool ($N \in [10^4, 8.78\times 10^5]$) and a fresh disjoint 200-field higher-conductor pool ($N \in [8.94\times 10^5, 2.93\times 10^6]$, 200/200 argument-principle verified). | On the initial pool, $X = 300$ ($U = 3.1$, 1.6 ms) finds $24/25$ ($96\%$) outliers at $K = 25$ ($6.34\times$ enrichment over conductor-matched random). On the fresh higher-conductor pool, smoothing width $U$ drives the observable loss (AFE oracle Spearman rises from $0.817$ at $U = 1.8$ to $0.995$ at $U = 5.2$), while finite-prime loss vanishes early: optimal operating points depend on budget $K$ — $(X = 1{,}000, U = 5.2)$ hits $20/20$ ($100\%$) at $K = 20$, while $(X = 100, U = 3.2)$ hits $20/20$ ($100\%$) at $K = 40\text{--}50$. |
| **`tools/invert_equal_conductor_pairs.py`** & **`tools/multiplet_joint_decoder.py`** | **Blind Inverse Problem & Joint Multiplet 2-Partition Decoder (Zeros $\to$ Local Euler Factors).** Given only independent AFE zero lists up to height $T$, decodes distinguishing primes and trace signs pairwise across 70 pairs ($N \le 5\times 10^5$, 78/78 arg-principle verified) and jointly across all 15 size-$\ge 3$ multiplets ($m \in \{3,4,5\}$, 57/57 arg-principle verified) enforcing exact cocycle and 2-partition constraints. | Pairwise across 70 pairs: first-prime + sign hits **94.3%** (66/70) at $T = 14$ and **100.0%** (70/70, 0 sign flips) at $T = 22$ ($p \le 43$ precision $91.8\%$, recall $91.4\%$). **Joint multiplet decoder** lifts blind from-scratch exact 2-partition recovery by **$+22.1 \pm 4.1\%$** at $T = 10$ ($50.8\%$ vs. $28.7\%$) and **$+33.4 \pm 5.4\%$** at $T = 14$ ($75.4\%$ vs. $42.0\%$, eliminating $52.2\%$ pairwise cocycle violations). On the narrower single-entry database audit task (one flipped trace at $p \in \{7,13,19\}$), it pinpoints **144/144 (100.0%)** corrupted records with **0/38 (0.0%)** clean false alarms at $T \ge 14$. |
| **`tools/positivity_scale_test.py`** | **Weil Positivity Near-Saturation & $v = \log p/\log N_b$ vs. $w = \log p/U$ Scale Test.** Measures exact positivity saturation at $t = 0$ on 75 AFE pairs and bins $p \neq 3$ compensation in conductor scale $v$ vs. taper scale $w$ across 3 conductor bands $\times$ 4 taper widths $U \in \{4.5, 6.0, 7.5, 9.0\}$. | On 75 AFE pairs ($U = 7.5$), $\widehat{W}_{\mathrm{II}}(0) = 0.23272$ and $C_3(0) = -0.56943$ force $R_{\min} = +0.33671$ vs. observed $R_{\mathrm{obs}} = +0.40669$ (**82.8% saturated**, excess $= \widehat{W}_{\mathrm{I}}(0) = +0.06998$). Across all 4 values of $U$ in Low-$N$ ($[10^4, 2\times 10^5]$), $91\text{--}98\%$ of compensating weight stays inside a conductor-relative band around the square-root scale ($N^{0.35}$ to $N^{0.65}$, peaking near $N^{0.60}$), while $\bar{w}$ shifts nearly $2\times$ ($1.14 \to 0.65$). |
| **`tools/two_pass_low_zero_search.py`** | **Frozen Two-Pass Low-Zero Cascade on Brand-New Unseen Conductor Range.** Freezes Pass 1 $(100, 3.2) \to$ shortlist $2K$, Pass 2 $(1000, 5.2) \to K \to$ AFE and evaluates once on 200 unseen fields in $N \in [2.94\times 10^6, 8.56\times 10^6]$ (200/200 arg-principle verified). | Spending one-tenth of the full solve budget ($20/200$ AFE calls; $5.13$ s vs. $51.29$ s brute-force) finds nine-tenths of the targets (**18/20 = 90.0%**, **7.20x enrichment**), matching single-pass deep ($18/20$) and beating single-pass fast ($13/20 = 65\%$) by $+25$ pp. Shortlist $50$ ($2.5\times K$) finds $19/20$ true outliers, whereas shortlist $60$ ($3.0\times K$) reproduces $100\%$ of Pass 2's top-20 choices. Screening time alone scales $5.49\times$ faster at $10^5$ fields ($0.34$ s vs. $1.87$ s). |
| **`tools/adaptive_afe_zero_finder.py`** | **Thread A: Explicit-Formula-Guided Adaptive AFE Zero-Finder.** Compares Uniform Dense Grid (`dt=0.04`), Coarse + Smart Blind Bisection, Coarse + Explicit-Formula Residual Radar, and Valley-Sampling + Radar on 60 cubic fields ($1{,}320$ certified zeros) at 100% argument-principle completeness. | **Coarse + EF Residual Radar** wins overall: **11,219** total `Z(t)` evals (`8.50`/zero incl. Brent polishing, `7.61` s) vs. **28,514** (`18.21` s; **2.54x fewer evals / 2.39x wall speedup**) for Uniform Dense and **12,470** (`8.30` s) for Smart Blind Bisect (**1.21x** vs. blind on tight-pair fields, up to **1.65x** on hardest tight pairs `b=73, 76`). |
| **`tools/bandlimited_slepian_triage.py`** | **Thread B: Strictly Bandlimited (Slepian / Bochner) Filters & GRH-Conditional Rank Upper Bounds.** Replaces truncated Gaussians with strictly support-limited `supp(h) <= [-log X, log X]` filters (`Bochner-Fejer`, `Bochner-Bohman`, `Bochner-Slepian`, `Direct-Slepian`) on unseen cubic Pool 3 + 52 curated rank-0..3 elliptic curves + 200 unbiased semistable elliptic curves vs. classic Mestre–Nagao sums (`tools/elliptic_utils.py`). | Compact frequency support removes the omitted-primes tail ($p > X$) identically; exact identity matches AFE zeros to **`1.5e-5`**. On 200 unbiased elliptic curves (32 with `r >= 2`), all bandlimited filters select **32/32 (100%)** even at `X=100` (beating Mestre–Nagao `30/32` & `31/32`). On 52 curated curves at `X=3000` (under GRH for $L(s,E)$ with numerical quadrature enclosure $\varepsilon_{\mathrm{quad}} = 2.2\times 10^{-3}$), the parity-adjusted upper bound **matched the catalog rank on 52/52 curves** (uniquely determining `r in {0, 1}` on `34/34`; matching `r in {2, 3}` from above on `18/18`, where an independent lower bound is required to rule out `r - 2`). On cubic Pool 3 (`X=1000`), `Direct-Slepian(1.8)` hits **20/20** recall and zero-tuning `Bochner-Fejer` hits **19/20** without Gibbs collapse. |
| **`tools/single_record_fault_auditor.py`** & **`tools/two_fault_single_record_auditor.py`** | **Thread C (+ Two-Fault Compound Audit): Single-Record Orthogonal Fault Classifier (No Twins Needed).** Audits a *single* isolated $L$-function record by decomposing its convolved-baseline residual across four nearly orthogonal subspaces (DC conductor error, discrete harmonic `PRIME_AP_ERROR`, Gaussian deleted zero, antisymmetric dipole displaced zero), with iterative peeling + alternating joint refinement for multi-fault records (`36` isolated $L$-functions: `20` cubic + `16` elliptic, `36/36` arg-principle verified). | Single-fault benchmark: **179/180 (99.4%)** across 5 classes (**100/100** cubic, **79/80** elliptic), **0/36** clean FAs, **35/36** exact prime pinpointed. **Blind 0-/1-/2-fault compound benchmark** (auditor not told fault count; legal Hasse-valid prime shifts + exact nonlinear harmonic templates): **180/180 (100.0%)** across all 5 suites (**36/36** clean `0` FAs, **36/36** single-fault `PRIME_AP` & `DISPLACED_ZERO` with `0` phantom 2nd alarms, **36/36** simultaneous `PRIME_AP + DISPLACED_ZERO` both fully repaired with `0` phantom 3rd alarms and mean `|delta_err|` cut from `0.0067` to `0.0014` by joint refinement, and **36/36** `CONDUCTOR + DELETED_ZERO`). |
| **`tools/elliptic_lattice_inversion.py`**, **`tools/diagnose_12_for_12_trade.py`**, **`tools/exact_sphere_audit_and_unseen.py`**, & **`tools/zero_precision_stress_test.py`** | **Thread D (+ Model/Search Diagnosis, Exact QR Sphere Decoding, Unseen-20 Validation & Zero-Precision Stress Test).** Recovers integer Frobenius traces $a_p \in \mathbb{Z} \cap [-2\sqrt{p}, 2\sqrt{p}]$ purely from complex-rotated Lavrik AFE zeros `(0, T]` (`40/40` certified curves across ranks `0–3`: `20` dev + `20` unseen), using a zero-truncation-free Hann dual window, prime-power first-null window truncation $u_{\max} = \log(q_{\mathrm{next}}(P_{\mathrm{fit}})) - 2\pi/T$, exact nonlinear $p^m$ coupling, and exact Schnorr–Euchner QR sphere decoding on all linear primes $p \ge 7$. | Baseline ablation at `T=25`: nonlinear $p^m$ coupling lifts exact recovery from **48.0%** (matched filter) and **55.0%** (`m=1` linear lattice) to **83.0% (166/200)**. **12-for-12 trade diagnosis (`diagnose_12_for_12_trade.py`):** separates right-edge model misspecification (`20/20` blind curves had `99.8%` of $\mathcal{L}(a_{\mathrm{true}})$ in unmodeled $p \ge 41$) from non-local $5^2 = 25$ search traps (`3/3` errors in `reveal_a31_and_a37`); applying the zero-parameter Hann-null boundary ($166 \to 195/200$) + harmonic-coupled search lifts blind `T=25, p<=29` to **200/200 (100.0%, `0.30` s)**. **Exact global QR sphere decoding (`exact_sphere_audit_and_unseen.py`, `~0.13` s / 20 curves):** certifies **40/40 `UNIQUE_TRUE`** across both dev-20 and **20 completely unseen curves** (`r = 0..3`, incl. additive reduction and rank-3 `5077a1`) at `p <= 29` (**400/400**, min `W/T = 6.63x`), `p <= 31` (**440/440**, min `W/T = 5.72x`), and `p <= 37` (**480/480**, `q_next = 49 = 7^2`, min `W/T = 1.14x` on `64a1`), while cleanly distinguishing `17 UNIQUE_TRUE` vs. `3 WRONG_BEATS_TRUE` at `T=20, p<=29` (**197/200**). **Zero-precision stress test (`zero_precision_stress_test.py`, 40 curves, 800 MC trials/cell):** **`>= 3` decimal places** suffices for **800/800 (100.0%)** at `p <= 29, 31`; **`>= 4` decimal places** suffices for **800/800 (100.0%)** at `p <= 37` (`64a1` flips `4/20` at `3dp`, all `4/4` caught by blind `L2 - L1 < 0.02`, and `p <= 37` degrades to `75.9%` at `2dp`). See [`ROADMAP.md`](ROADMAP.md). |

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
│   ├── core_spectra.py                # Shared FFT, Faddeeva kernel, convolved Weil baseline, RvM utilities
│   ├── lavrik_afe.py                  # Vectorized Lavrik incomplete-Gamma AFE solver (independent ground truth)
│   ├── missed_zero_radar.py           # Hybrid 1: Missed-zero, displacement dipole, and Lehmer-pair radar
│   ├── family_triage_scanner.py       # Hybrid 2: Refined Katz-Sarnak 1-level density and anomaly triage
│   ├── faddeeva_superres.py           # Application 1: Joint multi-sigma Faddeeva/Voigt fitter
│   ├── blackbox_conductor_rank.py     # Hybrid 3: Black-box conductor, pole, and rank pre-screener
│   ├── hooley_races_and_crypto.py     # Application 5: Hooley decomposition, races, cyclic codes, Wieferich
│   ├── equal_conductor_pairs.py       # Exp 1: Equal-conductor pair differences (K_6 vs K_12 + 204-pair census)
│   ├── baseline_and_edge_refinements.py # Exp 2: Convolved digamma, band-edge mass, higher p^m & ramified p=3
│   ├── blind_auditor_benchmark.py     # Exp 3: Blind zero-table auditor benchmark across 24 held-out fields
│   └── solver_budget_study.py         # Exp 4: From-scratch prime-cutoff solver-budget triage study
├── tests/
│   └── test_suite.py                  # Automated verification suite across all 9 tools and benchmarks
├── results/                           # Verified JSON outputs from all 9 tools and benchmarks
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
