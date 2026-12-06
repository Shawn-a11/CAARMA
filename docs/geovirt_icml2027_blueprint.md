# GeoVirt: Riemannian Tangent-Transported Virtual Distributions (ICML 2027 Blueprint & Mathematical Specification)

**Status:** Design specification + code-aligned experiment plan on `feat/open-readings` (2026-12-01).  
**Context:** Consolidates empirical findings from [handover_2026-12-01.md](handover_2026-12-01.md), fixes four mathematical/factual vulnerabilities in the initial draft, maps every paper claim to exact config arms in `configs/experiments/`, and sequences execution under the current compute constraints (**149 SU** shared on NCSA Delta; PSC Bridges-2 in maintenance until ~2026-12-14).

---

## 1. Theoretical & Diagnostic Contribution (Paper Section 3)

We turn three months of negative/null synthetic-speaker experiments into three quantitative failure laws on the hypersphere $\mathbb{S}^{d-1}$ under shared AM-Softmax with scale $s$ and margin $m$ (default $s=30, m=0.2$).

### Law 1: The Goldilocks Annulus of Virtual Prototypes (Corrected)

For a real unit embedding $x_i = \operatorname{unit}(f_\theta(u_i)) \in \mathbb{S}^{d-1}$ of class $y_i$ with unit classifier weight $w_{y_i}$, let $\theta_i = \arccos\langle x_i, w_{y_i}\rangle$ be its angular deviation from its own prototype, and decompose:
$$x_i = \cos\theta_i\, w_{y_i} + \sin\theta_i\, u_i \quad (u_i \perp w_{y_i},\; \|u_i\|=1).$$
For any virtual prototype $w_{\tilde c} \in \mathbb{S}^{d-1}$ with prototype-to-prototype cosine $\rho = \langle w_{\tilde c}, w_{y_i}\rangle$, decompose $w_{\tilde c} = \rho\, w_{y_i} + \sqrt{1-\rho^2}\, q_{\tilde c}$ ($q_{\tilde c} \perp w_{y_i}$). The **sample-to-prototype** cosine entering shared AM-Softmax is therefore:
$$\langle x_i, w_{\tilde c}\rangle = \rho\cos\theta_i + \sqrt{1-\rho^2}\sin\theta_i\,\langle u_i, q_{\tilde c}\rangle.$$

> **Correction vs. initial draft:** Do *not* substitute prototype cosine $\rho=0.80$ directly into $\exp(s\langle x_i, w_{\tilde c}\rangle)$ as $s\cdot 0.80=24.0$, and do *not* treat the single-pair standard deviation $1/\sqrt{d}\approx 0.072$ as the nearest-neighbor cosine of $M$ isotropic prototypes.

In shared AM-Softmax, the negative gradient weight of virtual class $\tilde c$ on real sample $x_i$ relative to its margin-penalized positive logit is governed by the ratio
$$r_i(\tilde c) = \exp\!\Big(s\big[\langle x_i, w_{\tilde c}\rangle - (\cos\theta_i - m)\big]\Big).$$

This yields three sharply separated regimes:

1. **Midpoint Intrusion Regime (CAARMA / SLERP, $\rho \approx 0.80$):**  
   False-negative gradient inversion ($r_i(\tilde c) > 1$) occurs whenever $\langle x_i, w_{\tilde c}\rangle > \cos\theta_i - m$, i.e., even at zero directional alignment ($\langle u_i, q_{\tilde c}\rangle = 0$) whenever
   $$\rho > 1 - \frac{m}{\cos\theta_i}.$$
   For typical training samples ($\cos\theta_i \in [0.70, 0.80]$, $m=0.2$), this threshold is $1 - m/\cos\theta_i \in [0.71, 0.75]$. Midpoint prototypes at $\rho \approx 0.80$ therefore cross the margin boundary for a large fraction of real utterances, producing false-negative repulsion that tears real class boundaries (explaining the observed Vox1-O EER collapse from **3.13% $\to$ 4.36%** when midpoints enter shared AM-Softmax).

2. **Isotropic High-Dimensional Vacuum (Uniform / Max-Repulsion Sampling):**  
   For a single random direction on $\mathbb{S}^{d-1}$, $\langle w_{\tilde c}, w_{y_i}\rangle$ has mean $0$ and standard deviation $1/\sqrt{d} \approx 0.072$ ($d=192$). For $M$ independent isotropic virtual prototypes, extreme-value concentration places the nearest prototype at
   $$\rho_{\max}(M, d) \approx \sqrt{\frac{2\ln M}{d}}.$$
   At $M=10^3$, $\rho_{\max} \approx 0.268$ (far below the real unseen boundary $\approx 0.48$), suppressing single-class negative weights by $\exp(30(0.268 - 0.48)) \approx 1.7\times 10^{-3}$. Even as $M \to 10^6$ (where $\rho_{\max} \approx 0.38$ and the aggregate isotropic denominator mass $M e^{0}$ becomes non-trivial), isotropic prototypes lie predominantly *orthogonal* to the anisotropic speaker submanifold (96 of 192 PCs carry 95% of real speaker variance), wasting negative capacity outside the active decision directions.

3. **Unseen Submanifold Goldilocks Annulus ($\rho \in [\tau_{\min}, \tau_{\max}] \approx [0.45, 0.52]$):**  
   Real unseen speakers (Vox1-O: median rank-1 cosine $0.49$; cleaned Vox2-test-92: $\approx 0.48$) inhabit a narrow cosine shell within the anisotropic submanifold—far enough from real centers to keep intrusion probability near zero, yet close enough along active principal directions to exert substantial boundary-sharpening gradients.  
   **Zero-hyperparameter calibration:** $[\tau_{\min}, \tau_{\max}]$ is set automatically to the `[0.05, 0.95]` quantiles of real training speakers' leave-one-out nearest-neighbor cosines (`nearest_band: [0.05, 0.95]`), audited offline against held-out unseen speakers in `tools/geovirt_subspace_offline_check.py`.

### Law 2: Point Collapse & Cross-Session Nuisance Mismatch (Corrected Statistic)

- On Vox1-O, **89%** of target trials (16,800 / 18,860) compare recordings from **different videos**, and the false-reject rate is **3.42%** across videos vs. **0.44%** within the same video (CAARMA, Vox1).
- Consequently, cross-video trials account for **~98.4% of all false rejections**:
  $$\frac{16{,}800 \times 0.0342}{16{,}800 \times 0.0342 + 2{,}060 \times 0.0044} \approx 98.4\%,$$
  and short utterances ($<4\text{s}$) suffer **5.45%** FRR.
- Representing virtual classes as single points or variance-collapsed midpoints (offline utterance $\text{MMD}^2 = 0.152$ vs. real split floor $0.011$; INSIDE reports synthetic within-class cosine $0.83$ vs. real $0.65$) exerts zero regularization on the encoder's cross-session nuisance sensitivity.

### Law 3: Decoupling Inertness & Low-Dimensional Distortion

- **Decoupling inertness:** Separating the synthetic softmax and scaling it by $1/N$ ($1/1211$) reduces the synthetic gradient to $\approx 0.002\%$ of total gradient energy.
- **2-D PaCMAP distortion:** Parametric 2-D PaCMAP preserves only $\approx 10\%$ of 192-D 10-nearest neighbors; using 2-D coordinates as a 192-D training objective violates local isometry (whereas keeping it as `train_encoder: false` display yields clean geometric diagnostics).
- **Unguarded joint diffusion collapse:** Backpropagating a high-dimensional denoising loss into the encoder without stop-gradient invites REPA-E-style representation flattening.

---

## 2. GeoVirt Method & Exact Gradient Analysis

GeoVirt consists of three minimal, differentiable modules implemented directly inside the unified `caarma/` slot architecture.

### Module A: Subspace-Prior Goldilocks Placement (`subspace_dim > 0`)

Instead of fitting an under-determined 192-D denoiser on $N \le 1{,}211$ speaker centers (or a singular sample covariance whenever $N < d$, such as Vox1-10% with $N=120 < 192$ or CUB-200 with $N=100 < 512$):

1. Fit a **sign-canonicalized top-$k$ PCA basis** $V_k \in \mathbb{R}^{d\times k}$ ($k \in \{16, 32, 64\}$) on real unit class directions $U$, aligned across refreshes via $\operatorname{sign}(\operatorname{diag}(V_k^{\text{prev}\top} V_k))$ so the latent coordinate frame never flips.
2. Standardize top-$k$ coordinates $z_k = ((u - \bar u) V_k) \oslash \sigma_k \in \mathbb{R}^k$ and model $p(z_k)$ by either:
   - **Subspace-Diffusion:** lightweight MLP denoiser in $\mathbb{R}^k$ with **stop-gradient** (`joint: false`) to prevent REPA-E collapse, or
   - **Subspace-Gaussian (PPCA):** $z_k \sim \mathcal{N}(0, I_k)$.
3. Reconstruct on $\mathbb{S}^{d-1}$ with **PPCA isotropic orthogonal residual matching** ($\sigma_\perp = \sqrt{\frac{1}{d-k}\sum_{j=k+1}^d \lambda_j}$, non-degenerate even when $N < d$; `anisotropic` orthogonal covariance and **Spectrum-Tempered Active-Subspace sampling** parameterized by `active_var_cutoff` and `spectrum_alpha` are also supported):
   $$w_{\tilde c} = \operatorname{unit}\!\Big(\bar u + \sum_{j=1}^{r_{\text{act}}} \tilde\lambda_j^{1/2} z_j v_j\Big), \quad r_{\text{act}} = \max\!\big(k,\, \min(d_{\text{cutoff}}, d, N-1)\big), \quad \tilde\lambda_j = \lambda_j^\alpha \frac{\sum_{i=1}^{r_{\text{act}}}\lambda_i}{\sum_{i=1}^{r_{\text{act}}}\lambda_i^\alpha}.$$
   Setting `active_var_cutoff: 1.0, spectrum_alpha: 1.0` (defaults) recovers exact PPCA/anisotropic covariance; setting `active_var_cutoff: 0.99, spectrum_alpha: 0.7` restricts sampling strictly to the empirically observed active manifold (zero variance in null coordinates $j > r_{\text{act}}$) while mildly whitening top eigenvalues to resist open-set $d^*$ collapse.
4. Apply the **Goldilocks Annulus + Mutual Repulsion Gate** using chunked GPU similarity checks (`chunked_max_cos`): accept $w_{\tilde c}$ iff $\max_{c \in \mathcal{C}_{\text{real}}}\langle w_{\tilde c}, w_c\rangle \in [\tau_{\min}, \tau_{\max}]$ and $\max_{c' \in \mathcal{W}_{\text{syn}}}\langle w_{\tilde c}, w_{c'}\rangle \le \tau_{\max}$.

**Pre-registered scientific stance:** Stage 1 offline evaluation (`tools/geovirt_subspace_offline_check.py`) compares Subspace-Diffusion vs. Subspace-Gaussian head-to-head on held-out speakers. If Diffusion wins by $\ge 5\%$ MMD² with comparable acceptance, headline Subspace-Diffusion; if Subspace-Gaussian ties or wins, headline the honest scientific finding (*Simple PPCA Subspace Geometry Matches or Beats Diffusion in Low-$N$ High-$D$ Regimes*).

### Module B: Differentiable Riemannian Tangent Transport (`residual_base: ema_mean`)

For each real unit embedding $x_i = \operatorname{unit}(f_\theta(u_i))$ of speaker $y_i$:

1. **Strip classifier-to-mean offset (~25% energy):** Anchor the tangent space at the speaker's detached **online EMA empirical unit mean** $\mu_{y_i} \in \mathbb{S}^{d-1}$ (initialized from all training embeddings at `start_epoch` and synced across DDP ranks once per main step in `end_batch`):
   $$v_i = \operatorname{Log}_{\mu_{y_i}}(x_i) = \frac{\operatorname{atan2}(n_i, c_i)}{n_i}\big(x_i - c_i \mu_{y_i}\big), \quad c_i = \langle x_i, \mu_{y_i}\rangle,\; n_i = \sqrt{\|x_i - c_i\mu_{y_i}\|^2 + \varepsilon^2}.$$
   *(Using smooth norm $\sqrt{\|\cdot\|^2+\varepsilon^2}$ eliminates the zero-tangent `NaN` backward singularity when $x_i = \mu_{y_i}$.)*
2. **Closed-form parallel transport along the geodesic $\mu_{y_i} \to w_{\tilde c}$** ($O(d)$, norm-preserving):
   $$\tilde v_i = \mathcal{P}_{\mu_{y_i}\to w_{\tilde c}}(v_i) = v_i - \frac{\langle w_{\tilde c}, v_i\rangle}{1 + \langle \mu_{y_i}, w_{\tilde c}\rangle}(\mu_{y_i} + w_{\tilde c}).$$
3. **Exponential map back onto $\mathbb{S}^{d-1}$** (unit norm by construction, eliminating norm explosion / fp16 overflow):
   $$\tilde x_i = \operatorname{Exp}_{w_{\tilde c}}(\tilde v_i) = \cos(\tilde n_i)\, w_{\tilde c} + \sin(\tilde n_i)\frac{\tilde v_i}{\tilde n_i}, \quad \tilde n_i = \sqrt{\|\tilde v_i\|^2 + \varepsilon^2}.$$
   *(Optional frozen per-virtual-class offset $\delta_{\tilde c}$ controlled by `use_identity_offset: true/false`.)*

#### Exact Gradient Decomposition & Mandatory Center-Loss Control

When `use_identity_offset: false`, norm preservation ($\|\tilde v_i\| = \|v_i\|$) implies the **exact positive-logit identity**:
$$\langle \tilde x_i, w_{\tilde c}\rangle = \cos(\|\tilde v_i\|) = \cos(\|v_i\|) = \langle x_i, \mu_{y_i}\rangle.$$
Differentiating the shared AM-Softmax loss $\mathcal{L}_{\text{syn}}(\tilde x_i)$ with respect to $x_i$ decomposes cleanly into two forces:
$$\nabla_{x_i} \mathcal{L}_{\text{syn}}(\tilde x_i) = \underbrace{s(p_{\tilde c} - 1)\,\nabla_{x_i}\langle x_i, \mu_{y_i}\rangle}_{\text{Term 1: radial contraction toward }\mu_{y_i}} + \underbrace{s \sum_{k \neq \tilde c} p_k \left(\frac{\partial \tilde x_i}{\partial x_i}\right)^{\!\top}\! w_k}_{\text{Term 2: virtual-neighborhood anti-nuisance push}}.$$

- **Term 1** contracts $x_i$ radially toward $\mu_{y_i}$ (similar to spherical Center Loss, weighted by the difficulty $1 - p_{\tilde c}$ of the virtual neighborhood).
- **Term 2** rotates the residual $v_i$ into **new directions** around $w_{\tilde c}$ and penalizes session-noise components that collide with real or virtual neighbors $w_k$ in the Goldilocks annulus.
- **Reviewer-proofing requirement:** To prove empirically that gains come from Term 2 (virtual-class geometric competition + transport) and not merely Term 1 (radial shrinkage), Table 3 includes a dedicated **`center_loss_control`** arm (`structure: center_loss`, pure $1 - \langle x_i, \mu_{y_i}\rangle$ contraction from epoch 16, zero virtual classes) alongside `geovirt_detached`.

#### Proposition 1 (Mandatory Angular Variance Collapse of Euclidean Residual Transfer on $\mathbb{S}^{d-1}$)

Let $x_i, \mu_y \in \mathbb{S}^{d-1}$ be unit vectors with intra-class cosine $\langle x_i, \mu_y\rangle = c \in (0, 1)$, so the Euclidean residual $r_i = x_i - \mu_y$ has squared norm $\|r_i\|^2 = 2(1 - c)$. Translating $r_i$ onto an independent target prototype $w_{\tilde c} \in \mathbb{S}^{d-1}$ and re-normalizing (Feature Transfer, CVPR 2019), where $\langle w_{\tilde c}, r_i\rangle \approx 0$ in high dimension, produces:
$$\cos\tilde\theta_{\text{Euc}} = \frac{\langle w_{\tilde c} + r_i,\, w_{\tilde c}\rangle}{\|w_{\tilde c} + r_i\|} \approx \frac{1}{\sqrt{1 + 2(1 - c)}} = \frac{1}{\sqrt{3 - 2c}}.$$
By elementary factorization, strict angular variance collapse holds for **every** $c \in (0, 1)$:
$$\frac{1}{\sqrt{3 - 2c}} > c \iff 1 - 3c^2 + 2c^3 = (c - 1)^2(2c + 1) > 0, \quad \forall c \in (0, 1).$$
Similarly, for two conditionally independent samples $x_1, x_2$ of class $y$ with real pairwise cosine $c^2$, the shared radial bias $(c-1)\mu_y$ induces $\langle r_1, r_2\rangle = (1 - c)^2$, inflating the Euclidean-transferred pairwise cosine to $\frac{1 + (1-c)^2}{3 - 2c}$ with strictly positive excess $\frac{2(c-1)^2(c+1)}{3 - 2c} > 0$.

- **Exact empirical confirmation (Stage 1 GPU, Job `24839542`):** Substituting the measured Vox1 held-out real intra-class cosine $c = 0.7268$ predicts $\cos\tilde\theta_{\text{Euc}} = \mathbf{0.8043}$, matching the measured Euclidean shift median **`0.8055`** to three significant figures (utterance $\text{MMD}^2 = 1.15 \times 10^{-4}$). In contrast, GeoVirt's norm-preserving parallel transport + exponential map is an exact isometry ($\langle\tilde x_i, w_{\tilde c}\rangle \equiv c$), yielding measured median **`0.7304`** and utterance $\text{MMD}^2 = \mathbf{4.28 \times 10^{-6}}$ (**27× lower** than Euclidean transfer, matching the real split floor $1.33 \times 10^{-5}$).

### Module C: Shared Partial Virtual FC (`neg_classes_per_batch > 0`, `mutual_crowding: none`)

To scale persistent virtual libraries from $M = 10^3 \to 10^6$ at $O(1)$ per-step memory while decoupling library coverage from softmax denominator pressure:
- Maintain a persistent bank $\mathcal{W}_{\text{syn}}$ of size $M$ gated **only against real prototypes** (`mutual_crowding: none`), because Stage 1 GPU measurements show natural virtual-to-virtual nearest-neighbor cosine rises smoothly from `0.305` (1k) $\to$ `0.361` (10k) $\to$ `0.406` (100k) $\to$ `0.445` (1M) with **0.0%** near-duplicates ($>0.90$) in **0.46 s** on 1×A40—exceeding the 1k-scale real `tau_high = 0.312` while remaining safely below the real positive margin boundary (`0.484`).
- Each step, sample $C_{\text{pos}}$ positive virtual classes and $C_{\text{neg}}$ disjoint negative virtual classes (`neg_classes_per_batch`), forming $K_{\text{active}} = C_{\text{pos}} + C_{\text{neg}}$ active virtual columns concatenated with all $N$ real classes in `AMSoftmax.shared`.
- **Calibrated $K_{\text{active}}$ operating window:** From Stage 1, 1,000 Goldilocks prototypes produce median real-sample `sum_neg / pos` weight `0.0281×`. By linear additivity over i.i.d. annulus draws, **$K_{\text{active}} \in [4{,}096,\; 8{,}192]$** places the aggregate virtual negative gradient in the **`0.11×–0.23×`** sweet spot (strong enough to sharpen boundaries without overwhelming real-class competition or requiring a $+\log(M/K_{\text{active}})$ offset that would push logits into the intrusion zone).

---

## 2.5 Verified Stage 1 GPU Results (Delta Job `24839542`, commit `57f39e5`, 1 min 03 s)

Full JSON artifact: `results_psc/geovirt_stage1_20261201_24839542/out/stage1/geovirt_stage1_report.json` (plus Stage 0 Job `24837345`: 95/95 unit tests + `fp32`/`16-mixed` golden-trace parity `max_abs_diff = 0.0`).

1. **Law 1 Intrusion Audit (real $\cos\theta_i - m$ median `0.484`):**
   - Midpoints (1k): **97.30%** intrusion rate, median `max_neg / pos` = **16.71×** (`sum = 25.78×`).
   - Goldilocks Subspace-Gaussian (1k): **1.37%** intrusion rate (vs. held-out real `0.77%`), `max_neg / pos` = `0.0054×` (`sum = 0.0281×`).
   - Isotropic Random (1k): `max_neg / pos` = `0.00052×` (**10× weaker**); Isotropic (100k) needs 100× classes just to match 1k Goldilocks proximity while inflating off-manifold sum mass to `0.505×`.
2. **Module A Showdown (Pre-registered Verdict: `diffusion_beats_gaussian_by_5pct = false`):**
   - `diffusion_k192_full` fails catastrophically (`copy_rate = 79.4%`, $\text{MMD}^2 = 0.01961$); `diffusion_k16_anisotropic` rescues diffusion by **54×** ($\text{MMD}^2 = 0.00036$), but `diffusion_k64` collapses again (`in_band = 1.0%`).
   - **`gaussian_k32_isotropic` (PPCA)** is locked as the **unified default across Speech and Vision**: highest Goldilocks acceptance (`66.4%`), exact Rank-1 match (`0.281` vs. held-out `0.281`, abs err `0.00024`), low $\text{MMD}^2 = 0.00014$, and strictly non-singular when $N < D$ (Vox1-10%: $120 < 192$; CUB-200: $100 < 512$; Cars-196: $98 < 512$). `gaussian_k32_anisotropic` ($\text{MMD}^2 = -0.00006$) is retained in Table 3 ablations.
3. **1M Packing Capacity (`gaussian_k32_anisotropic` on 1×A40):** 1,000,000 annulus-accepted virtual prototypes generated in **0.46 s** (2.17M IDs/s), `47.3%` acceptance, **0.0%** near-duplicates ($>0.90$), median nearest-other-virtual cosine `0.445` (`p95 = 0.487`).
4. **Dual-Scale Calibration & EMA Warm-up:** Classifier weights $U_{\text{held}}$ vs. $U_{\text{fit}}$ sit at median `0.281` (LOO `[q05, q95]` = `[0.255, 0.312]` covers 85%), while empirical utterance means $\mu_{\text{held}}$ vs. $\mu_{\text{fit}}$ sit at `0.418` (`[0.366, 0.502]`). Thus virtual columns $w_{\tilde c}$ are drawn from $U$'s Goldilocks annulus, while tangent residuals are anchored at $\mu_y$ (initialized by full-dataset exact empirical mean at epoch 16 in speech, or continuous EMA warm-up with momentum 0.9 from epoch 1 in vision).

---

## 2.6 Conic Extrapolation Angle, Wendel Transition, 2-D PaCMAP Collapse & Nuisance Subspace Alignment (CPU Audits)

Addressing Balestriero, Pesenti & LeCun (arXiv:2110.09485v2, Section 4 Open Problems) on hyperspherical open-set geometry via `tools/geovirt_conic_diagnostics.py` (executed on saved VoxCeleb1 3.11 features: `71,279` utterances, `1,211` speakers, `192-D`, and saved 2-D PaCMAP projections):

### 1. Hyperspherical Conic Extrapolation Angle ($\phi_{\text{ext}}$ and Local $k$-NN $\phi_{\text{ext}}^{(k)}$)

On $\mathbb{S}^{d-1}$, a raw Euclidean convex-hull LP (`in_convex_hull_lp`, $\sum \alpha_i = 1, \alpha_i \ge 0$) is mathematically degenerate because the unit sphere is strictly convex—no unit vector lies in the Euclidean convex hull of distinct unit vectors, labeling even SLERP midpoints as $100\%$ pseudo-extrapolation. Replacing it with the **spherical conic extrapolation angle** onto the positive cone $\operatorname{Cone}(W) = \{W^\top \alpha : \alpha \ge 0\}$ via exact Lawson–Hanson NNLS ($p^* = W^\top \alpha^* = \arg\min_{\alpha \ge 0} \|W^\top \alpha - q\|_2$):
$$\phi_{\text{ext}}(q;\, W) \triangleq \min_{p \in \operatorname{Cone}(W)\setminus\{0\}} \arccos\!\left\langle q,\, \frac{p}{\|p\|}\right\rangle = \arcsin\!\big(\|q - p^*\|_2\big) \quad (p^* \neq 0, \text{ else } 90^\circ),$$
and its **$k$-NN local cone counterpart** $\phi_{\text{ext}}^{(k)}(q;\, W) \triangleq \phi_{\text{ext}}(q;\, W_{\text{NN}_k(q)})$ ($k=32 \ll d$), cleanly separates interpolation from open-set extrapolation across BOTH empirical means $\mu_y$ and classifier weights $W$:

| Query Group | $\mu_y$: $N=100$ (Glob / $k=32$) | $\mu_y$: $N=300$ (Glob / $k=32$) | $\mu_y$: $N=1011$ (Glob / $k=32$) | $W$: $N=300$ (Glob / $k=32$) | $W$: $N=1011$ (Glob / $k=32$) |
|---|---|---|---|---|---|
| **SLERP / CAARMA Midpoints** | `0.00° / 0.00°` | `0.00° / 0.00°` | `0.00° / 0.00°` | `0.00° / 0.00°` | `0.00° / 0.00°` |
| **Held-out Real Speakers (200)** | `46.62° / 49.38°` | `31.66° / 41.06°` | **`14.50° / 35.52°`** | `10.47° / 43.46°` | **`0.00° / 37.15°`** |
| **PPCA ($k=32$, iso, $\alpha=1.0$)** | `40.32° / 41.50°` | **`33.82° / 43.20°`** | `26.94° / 42.72°` | `20.27° / 43.62°` | `0.00° / 44.17°` |
| **Full Aniso Gaussian** | `34.82° / 36.08°` | `28.25° / 38.23°` | `12.44° / 36.57°` | `6.34° / 37.04°` | `0.00° / 35.12°` |
| **Active Tempered (`0.99`, $\alpha=0.7$)** | `37.71° / 39.62°` | **`29.20° / 39.73°`** | **`14.90° / 37.96°`** | `5.73° / 38.54°` | **`0.00° / 36.80°`** |
| **Uniform Random $\mathbb{S}^{191}$** | `65.05° / 65.86°` | `55.34° / 61.32°` | `41.93° / 56.80°` | `26.63° / 55.03°` | `0.00° / 50.96°` |

**Three theoretical & algorithmic consequences established by this table:**
1. **Precision Wendel Phase-Transition Clarification:** Wendel's theorem places the $N = 2d$ full-cone phase transition at distributions that are **centrally symmetric around the origin**. In Vox1 3.11 ($d=192$), empirical speaker means $\mu_y$ (`erank=94.0, d95=96, d99=122`) retain $\phi_{\text{ext}} = 14.50^\circ$ even at $N=1,011 \gg 2\times 122 = 244$ due to three reinforcing factors: (i) the lower active rank $d_{99}=122$, (ii) a strong **non-zero mean cone offset** ($\|\bar\mu\|_2 = 0.1362 \gg 0.029$ expected for 1,211 isotropic unit vectors, violating central symmetry), and (iii) steep spectral anisotropy + weak residual tails. By contrast, classifier weights $W$ are nearly centrally symmetric ($\|\bar w\|_2 = 0.0219$, `erank=117.1, d99=135`), so at $N=1,011 > 2\times 135$, **global $\phi_{\text{ext}}$ in $W$-space collapses strictly to `0.00°`** across every query group—directly motivating our **paired $(\phi_{\text{ext}}, \phi_{\text{ext}}^{(k)})$ metric** ($k=32$), which stays scale-invariant (`37.15°` real vs `0.00°` SLERP at $N=1,011$) all the way to $M=10^6$.
2. **Null-Space Leakage vs. Low-$N$ Truncation Tradeoff:** At $N=1,011$, `PPCA (k=32, iso)` overshoots held-out real $\phi_{\text{ext}}$ (`26.94°` vs `14.50°` in $\mu_y$, `44.17°` vs `37.15°` local in $W$) because isotropic orthogonal variance leaks $\sim 57\text{–}70/160$ of residual energy into dead/null dimensions (`> d99`). **Active-Spectrum Tempering** (`active_var_cutoff: 0.99`, `spectrum_alpha: 0.7`, strictly zero variance outside `r_act`) eliminates null-space leakage, matching held-out real speakers to **`0.40°` globally in $\mu_y$ (`14.90°` vs `14.50°`) and `0.35°` locally in $W$ (`36.80°` vs `37.15°`)**. Conversely, when $N=100 < d_{99}$, `r_act=81` misses unobserved real active dimensions (yielding `37.71°` vs real `46.62°`), while at **Vox1-300 ($N=300$)** both **`PPCA (k=32, iso)`** (`33.82° / 43.20°`) and **`Active Tempered (0.99, 0.7)`** (`29.20° / 39.73°`) bracket held-out real speakers (`31.66° / 41.06°`) closely.

### 2. JLL Infeasibility & Real-Data Figure 5 Replication on 2-D PaCMAP

By the Johnson–Lindenstrauss lemma, preserving pairwise distances within $1\pm\varepsilon$ ($\varepsilon=0.2$) for $N=1,211$ speakers requires $d_{\text{JLL}} \ge \frac{24\ln 1211}{3(0.2)^2 - 2(0.2)^3} \approx \mathbf{1{,}639} \gg 192$—rendering Euclidean-faithful 2-D projection impossible. On all three saved Vox1 2-D PaCMAP embeddings (`results_psc/param_map_20261105/`), replicating Balestriero et al. Figure 5 confirms total inversion of global extrapolation:
- `param_map_points_centres_b1024.npz` (18 hull vertices): **`100.0%` (40/40)** unseen Vox1-O speakers fall strictly **inside** the 2-D training convex hull (vs. `96.4%`, `482/500` of midpoints);
- `param_map_points_centres_b64.npz` (11 hull vertices): **`100.0%` (40/40)** Vox1-O inside (`93.6%` midpoints);
- `param_map_points_utterances_b1024.npz` (17 hull vertices): **`100.0%` (40/40)** Vox1-O inside (`98.2%` midpoints).

Whereas in 192-D spherical space SLERP midpoints have $\phi_{\text{ext}}^{(32)} \equiv 0^\circ$ and unseen Vox1-O / held-out speakers lie at $\phi_{\text{ext}}^{(32)} \approx 35^\circ\text{–}37^\circ$ ($0\%$ overlap), 2-D PaCMAP folds $100\%$ of unseen test speakers inside the training convex hull.

### 3. Intra-Class Nuisance Subspace Alignment ($\mathcal{A}_{\text{nuis}}$) & Disciplined Division of Claims

Parallel-transporting all `71,279` Vox1 utterance tangent vectors $v_i^{(c)} = \operatorname{Log}_{\mu_c}(x_i)$ to $T_{\bar\mu}\mathbb{S}^{191}$ (orthogonality error $9.02\times 10^{-17}$, norm error $2.22\times 10^{-16}$; pooled tangent `erank=123.26, d95=115, d99=137`), we measure pairwise cross-speaker Grassmann alignment $\mathcal{A}_{\text{nuis}}(r) = \mathbb{E}_{c_1\neq c_2}[\frac{1}{r}\|V_{c_1}^\top V_{c_2}\|_F^2]$ over 200 speakers ($\ge 55$ utts/speaker) against same-speaker video-disjoint split-halves (176 speakers):
- $r=1$: `0.0111` vs random `0.0052` (**`2.12×`**), within-speaker split ceiling `0.0783`;
- $r=5$: `0.0529` vs random `0.0262` (**`2.02×`**), ceiling `0.1235`;
- $r=20$: `0.1940` vs random `0.1047` (**`1.85×`**, reaching **`79.3%`** of the within-speaker cross-video ceiling `0.2445`);
- Global shared top-`32 / 64 / 96 / 128` nuisance PCs capture **`39.6%` (`2.37×`) / `68.0%` (`2.03×`) / `87.7%` (`1.74×`) / `97.9%` (`1.46×`)** of individual speaker tangent variance.

**Strict Paper Claim Boundary:**
- $\mathcal{A}_{\text{nuis}} \approx 2\times$ random establishes the **physical validity of cross-speaker tangent borrowing** on VoxCeleb (cross-video channel/microphone/noise shifts live largely in a shared nuisance subspace).
- The unique advantage of **Riemannian parallel transport over Euclidean residual shift** rests **strictly on Proposition 1** (exact geodesic norm/curvature isometry eliminating $0.727 \to 0.806$ variance collapse and lowering utterance $\text{MMD}^2$ by **27×**)—NOT on differential subspace alignment (`Cross-Spk PT 0.0529` vs. `Cross-Spk Euc 0.0527`).

---

## 3. Exact Mapping to Codebase (`feat/open-readings`)

All GeoVirt components and controls are registered cleanly with **zero changes to `caarma/train.py` or `caarma/components/losses.py`**, preserving 100% of existing baseline hashes and `caarma_3p11` golden-trace parity:

| Paper Component / Ablation | Code Location | Config Arm (`configs/experiments/`) |
|---|---|---|
| Safe zero-tangent `log_map` / `exp_map` | `criterion/reparam_speaker_generator.py` | Shared across all residual/distribution arms |
| Subspace PCA fit/encode/decode + active-spectrum tempering + chunked crowding | `src/caarma/components/identity_diffusion.py` | `subspace_dim: 32`, `subspace_residual`, `active_var_cutoff`, `spectrum_alpha` |
| Online EMA empirical mean $\mu_y$ + pure tangent | `src/caarma/components/identity_diffusion.py` | `geovirt_ema_mean.yaml`, `geovirt_pure_tangent.yaml` |
| GeoVirt (Subspace-Gaussian / Subspace-Diffusion) | `src/caarma/components/identity_diffusion.py` | `geovirt_subspace_gaussian.yaml`, `geovirt_subspace_diffusion.yaml` |
| GeoVirt detached & Euclidean controls | `src/caarma/components/identity_diffusion.py` | `geovirt_detached.yaml`, `geovirt_euclidean.yaml` |
| Module C Partial Virtual FC ($C_{\text{pos}} + C_{\text{neg}}$) | `src/caarma/components/identity_diffusion.py` | `geovirt_partial_fc_10k.yaml` |
| Spherical Center Loss control (Term 1 isolation) | `src/caarma/components/structure.py` (`center_loss`) | `center_loss_control.yaml` |
| Stage 1 offline Subspace + Law 1 + 1M packing check | `tools/geovirt_subspace_offline_check.py` | Standalone CLI (Kaggle T4 / Delta GPU) |
| Conic $\phi_{\text{ext}}$ / 2-D PaCMAP Fig. 5 / $\mathcal{A}_{\text{nuis}}$ audit | `tools/geovirt_conic_diagnostics.py` | Pure-NumPy local/CPU audit on saved embeddings |
| Unit tests (all GeoVirt invariants) | `tests/test_geovirt.py` (wired into `scripts/delta/golden_trace.sh`) | Verified on Delta GPU check |

---

## 4. Aligning Massa's Asks & Upgrading to ICML Evaluation Protocol

| Massa's Ask | Placement in GeoVirt Paper | Concrete Arms / Artifacts |
|---|---|---|
| 1. Diffusion generates new speakers | **Module A:** diagnose 192-D small-$N$ failure, introduce Subspace-Diffusion ($k\in\{16,32,64\}$), compare fairly against PPCA Subspace-Gaussian | `tools/geovirt_subspace_offline_check.py`, `geovirt_subspace_diffusion.yaml` vs `geovirt_subspace_gaussian.yaml` |
| 2. Joint training | **Table 3 ablation:** Joint (no stop-grad) vs Stop-grad vs differentiable parallel transport gradient | `joint_diffusion.yaml`, `joint_diffusion_stopgrad.yaml`, `geovirt_subspace_gaussian.yaml`, `geovirt_detached.yaml` |
| 3. PaCMAP structure loss / visualization | **Law 3 + Figure 4:** 10% 10-NN preservation + `joint_diffusion` vs `joint_diffusion_structure_display` ablation; 2-D PaCMAP kept as diagnostic figure | `joint_diffusion_structure_display.yaml`, `joint_diffusion_no_structure.yaml` |
| 4. ReDimNet2 (Frozen/LoRA/Full) | **Table 4 (Foundation Model Adaptation):** explicitly disclose B6 Vox2 pretraining; evaluate on leak-free cross-domain / cross-architecture benchmarks | `redimnet2_lora*.yaml`, `redimnet2_full*.yaml`, `redimnet2_head*.yaml` |

**ICML Evaluation Protocol Upgrade (replacing legacy best-epoch AMP):**
- **Main tables:** Fixed-schedule last-epoch (or last-3-epoch SWA) OR 5%-held-out-speaker validation checkpoint selection; **fp32 cosine scorer**; **3 random seeds** reporting Mean $\pm$ Std for both **EER** and **$\text{minDCF}_{0.01}$** on **Vox1-O** and **Vox2-test-Unseen (92 speakers)**.
- **Appendix alignment row only:** Legacy single-seed AMP best-epoch on Vox1-O to align historically with CAARMA (3.09% / 3.11%).

---

## 5. Compute-Realistic Gated Schedule (149 Delta SU + PSC Recovery)

Full 3-seed Table 1 + Table 3 + Table 4 on Vox1-100% requires ~850–900 SU (~18 SU/run on Delta `gpuA40x4`), exceeding the current shared **149 SU** Delta balance. We therefore gate every stage strictly before scaling:

| Stage | Platform & Budget | Goal & Go/No-Go Gate |
|---|---|---|
| **Stage 0 (Now)** | Delta **~0.25 SU** | Push branch, run `scripts/delta/golden_trace.sh` (must pass `test_geovirt` + all existing tests + fp32/fp16 golden trace parity). Obtain Massa's approval on Delta Vox1 data & ICML protocol. |
| **Stage 1 (Week 1)** | **0 Delta SU** (Kaggle T4, saved `embeddings.npy`) | Run `tools/geovirt_subspace_offline_check.py`. Lock subspace dim $k$, decide Subspace-Diffusion vs Subspace-Gaussian, verify Law 1 intrusion rates and 1k $\to$ 1M packing capacity. |
| **Stage 2 (Week 1–2)** | **0 Delta SU** (Kaggle T4) | Run **Table 2 Fine-Grained Vision Pilot (CUB-200-2011 / Cars-196)**: `Base / CenterLoss / MemVir / GeoVirt-detached / GeoVirt` (3 seeds). Confirms core gradient mechanism across modalities at zero cluster cost. |
| **Stage 3 (Week 2, pre-Dec 14)** | Delta **~20–30 SU** | Run **Low-Speaker Scarcity Speech Pilot** on Massa's existing ~336-speaker Vox1 subset (~Vox1-25%, ~4.5 SU full / ~2.2 SU branched from epoch 15): `R0 / center_loss_control / r1_gaussian / geovirt_detached / geovirt_subspace_gaussian` (+ `geovirt_subspace_diffusion` if Stage 1 passes). **Stop rule:** GeoVirt must beat `R0`, `center_loss_control`, and `geovirt_detached` by $> 0.4\%$ EER with clear cross-video FRR drop. |
| **Stage 4 (Post-Dec 14)** | PSC Bridges-2 | Scale full 3-seed Table 1 (Vox1-10%/25%/100% on Vox1-O + Vox2-92), full Table 3 (with epoch-15 full resume + Partial Virtual FC $1\text{k}\to 1\text{M}$), and Table 4 (ReDimNet2 / ECAPA-TDNN) for late-Jan ICML 2027 deadline. |
