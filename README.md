# AISI 316L Plasma Nitriding Atomistic MD Studio v4.2 (Monotonic Active-Depth Horizon + Tight r-RESPA | 5 Workflows | 46,000 Atoms)

Publication-grade Atomistic Molecular Dynamics (MD) simulator, 8D Closed-Loop RBF + L-SHADE global optimizer, and 100% True 1:1 Physical Scale Multi-Angle 5-Minute 1080p Video Studio built in **Rust 1.100 (Edition 2024)**.

## v4.2 Breakthroughs (Zero-Loss Speedup + Clean 5-Workflow Pipeline)
1. **Monotonic Active-Depth Horizon (`src/solver.rs`, verified in Test 21):**
   - On thick `10×10×115` (`46,000`-atom, `412.85 Å`) crystals, only the top active depth (`>= 18 Å` ahead of the deepest ion/recoil) plus an exact **`3`-unit-cell (`10.77 Å > 2 × R_CUT`) frozen Many-Body EAM support buffer** is evaluated and integrated — delivering **`0.000e0 eV/Å` force difference** vs the full 46,000-atom crystal while cutting atom/Verlet/CSR work by **4×–13×**!
2. **Tight Symplectic Active-Zone r-RESPA + `R_SKIN = 1.10 Å` (`src/solver.rs`, `src/physics.rs`):**
   - `RESPA_HALO_R = 3.40 Å` (10× fewer `active_mm_pairs` in inner sub-cycling, exact ±1 cell lookup) + `DT_MAX_FS = 0.40 fs` + `R_SKIN = 1.10 Å` (~40% fewer cascade Verlet rebuilds) + `768`-bin Knot-Aligned Quintic Hermite $r^2$ spline (`504 KB` L2-fit, `4.36e-13 eV`).
3. **5 Independent Smart Auto-Linked GitHub Actions Workflows (`.github/workflows/`):**
   - `01a_angle_zoom_val.yml`: 21 Self-Tests + 8-Runner Validation + 3-Level Angle Zoom (`0.01°`) → exports `wf01-locked-params`.
   - `01b_opt_8d_lshade.yml`: Dedicated 20-Runner 8D Closed-Loop RBF + L-SHADE Optimization + 5-Runner Verify + Figs 6–7.
   - `02_trials_800_thick.yml`: 40 × 20 = 800 Independent 46k-Atom Trials (auto-linked to `01A`).
   - `03_ensemble_10k_thick.yml`: 20 × 500 = 10,000-Ion Parallel Ensemble + Cumulative Dose (auto-linked to `01A`).
   - `04_cinema_studio_3d.yml`: 3-Column 46k-Atom 3D Studio + 5-Minute Multi-Angle 1080p Documentary (auto-linked to `01A + 01B + 02 + 03`).
