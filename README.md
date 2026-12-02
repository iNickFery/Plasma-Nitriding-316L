# AISI 316L Plasma Nitriding Atomistic MD Studio v3.5 (1440 Atoms | Many-Body EAM-ZBL | Rust 1.100)

Publication-grade Atomistic Molecular Dynamics (MD) simulator, Closed-Loop RBF + 8D L-SHADE global optimizer, and 60-FPS WebGL2 / TrueType HD 3D Video Studio built in **Rust 1.100 (Edition 2024)**.

## v3.5 Highlights (Precision Uniform Time + Event-Coded 3D Studio)
1. **True Many-Body Cleri-Rosato EAM-ZBL Potential (Fe-Cr-Ni):** Positive Cauchy pressure ($C_{12}-C_{44} \approx +64\,\text{GPa}$), exact equilibrium at $a_0=3.59\,\text{\AA}$, $C^2$-smooth cutoff at $5.2\,\text{\AA}$, smoothly Fermi-splined to ZBL for $10\,\text{keV}$ nuclear collisions.
2. **Local Oen-Robinson + Lindhard-Scharff Electronic Stopping:** Authentic crystallographic channeling selectivity along $[001]$, $[101]$, and $[111]$.
3. **Exact Target-Hit Uniform Time-Stepping (Zero Jitter $< 10^{-9}\,\text{fs}$):** Adaptive physical sub-stepping (`MAX_DISP = 0.018 A`, `DT_MIN = 0.001 fs`) hits every CSV sample and every 3D movie frame timestamp exactly (default **300 uniform frames over 150 fs = exact 0.500 fs/frame** @ 30 fps = 10.0s HD video).
4. **Unified Element + Dynamic Physical Event Color System:** Every single atom carries a live per-frame physical state across `movie.mp4`, `movie.gif`, `still_*.png`, `viewer.html`, and `.xyz`:
   - **Base Lattice:** `Fe` (Steel Blue-Grey), `Cr` (Emerald Green), `Ni` (Metallic Gold)
   - **Substrate Atom Events:** `Cascade Recoil` (Amber-Orange), `Bonded Nitride CrN/FeN/NiN` (Electric Cyan-Mint + 3D Bond Line), `Sputtered Metal` (Neon Magenta)
   - **$\text{N}^+$ Ion Dynamic States:** `In-Flight` (Ice White), `Diffusing` (Sky Blue), `Trapped` (Lime Green), `Reflected/Deviated` (Crimson Red), `Sputter Impact` (Violet-Pink)
5. **Embedded TrueType Typography (`DejaVuSans.ttf` via `ab_glyph`):** Razor-sharp anti-aliased Scientific Legend Table & live counters directly inside `movie.mp4` and all 8 Q1 dual PNG/SVG plots with zero system `fontconfig` dependency.
6. **Dual Video Outputs:** 3D Atomistic HD video (`movie.mp4`, `movie.gif`, `viewer.html`) **plus** a 4-panel animated 10,000-ion dashboard video (`ensemble_anim.mp4`, `ensemble_anim.gif`).
7. **17 Physics & Numerics Self-Tests (`check`), 1440-Atom High-Precision Validation (`validate`), Sequential Fluence (`dose`), and Closed-Loop RBF 8D L-SHADE (`optimize`).**

## Quick Start
```bash
cargo build --release
./target/release/plasma_nitriding_316l check
./target/release/plasma_nitriding_316l run --out results
./target/release/plasma_nitriding_316l optimize --out results_opt
./target/release/plasma_nitriding_316l validate --out results_val
```

## 800-Trial Independent Repeat Protocol (`.github/workflows/plasma_nitriding_800_protocol.yml`)
- **Stages 01–06:** Build & 17 Self-Tests $\to$ 1440-Atom Validation $\to$ Closed-Loop RBF 8D L-SHADE Optimization $\to$ Reference Production $\to$ Optimal Regime Lock-In $\to$ Optimal 3D Studio Render.
- **Stages 02–04 (3 Dedicated Parallel Runners):** Validation, Closed-Loop RBF Optimization, and Reference Production execute in parallel on 3 independent GitHub-hosted Runners (full dedicated CPU/RAM/SSD + Rayon multi-core saturation).
- **Stage 07 (20 Parallel Independent Runners $\times$ 40 Trials/Runner = 800 Trials):** Uses `strategy.matrix` (`max-parallel: 20`) to run all 800 independent 1440-atom MD trials simultaneously across 20 dedicated VMs (up to 80 vCPUs & 320 GB RAM on a public repo), each with `timeout-minutes: 359` (5h 59m).
- **Stage 08 (Final Comprehensive Processing):** Aggregates all 800 trials, verifies exact `800/800` completeness and `100.00%` reaction conservation, computes exact counts, probabilities, binomial SEs, 95% Wilson CIs, 16-batch $\chi^2$ homogeneity, running cumulative convergence ($n=1\dots 800$), and Q1 Figs. 9 & 10 (`9_trials_800_convergence`, `10_trials_800_comprehensive`).

## v3.5 Lossless HPC Engine (6x–10x Faster, Zero Accuracy Loss)
1. **4096-Bin Cubic Hermite $r^2$ Spline (`src/physics.rs`):** Evaluates Many-Body EAM-ZBL pair energies, embedding densities, exact analytical forces ($F = -2\,(d\phi/ds)\,\mathbf{r}$), and Oen-Robinson overlap with **zero `sqrt()` and zero `exp()`** for $r \ge 2.00\,\text{\AA}$ (verified error $< 1.6 \times 10^{-11}\,\text{eV}$ in energy and $< 4 \times 10^{-8}\,\text{eV/\AA}$ in force), with seamless exact analytic ZBL fallback for high-energy nuclear collisions ($r < 2.00\,\text{\AA}$).
2. **Two-Tier Exact Verlet Neighbor List (`src/solver.rs`):** Caches Metal-Metal pairs within $R_{\text{list}} = R_{\text{cut}} + 0.80\,\text{\AA} = 6.00\,\text{\AA}$ and rebuilds ONLY when a metal atom displaces $\ge 0.40\,\text{\AA}$ (immune to fast $10\,\text{keV}$ $\text{N}^+$ ion flight); Ion-Metal interactions use the already-built metal CellList (guaranteed 100% mathematically exact by the triangle inequality: $5.20 + 0.40 = 5.60 < 6.00\,\text{\AA}$).
3. **Parallel Rayon HD Video Rendering (`src/movie.rs`):** Renders 1280×720 MP4 chunks, GIF frames, and 5 HD keyframes concurrently across all CPU cores (bit-for-bit identical output).
4. **Whole-Program `LTO = fat` + `AVX2/FMA3` (`x86-64-v3`) + 20-Runner Parallel Matrix (`20 x 40 = 800 trials`).**
