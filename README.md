# AISI 316L Plasma Nitriding Atomistic MD Studio v4.0 (Ultra-Precision Physics | 5-Min Multi-Angle 1080p Documentary | 46,000 Atoms)

Publication-grade Atomistic Molecular Dynamics (MD) simulator, 8D Closed-Loop RBF + L-SHADE global optimizer, and 100% True 1:1 Physical Scale Multi-Angle 3D Video Studio built in **Rust 1.100 (Edition 2024)**.

## v4.0 Breakthroughs
1. **Unparalleled Physical & Numerical Accuracy (`src/physics.rs`, `src/solver.rs`, `src/check.rs`):**
   - **Dual Displacement + Force-Acceleration Adaptive Velocity-Verlet:** $\Delta t = \min(0.012\,\text{\AA}/v_{\max},\,\sqrt{0.002\,\text{\AA}/a_{\max}}) \in [0.0002, 0.25]\,\text{fs}$ — reduces head-on $10\,\text{keV}$ ZBL nuclear collision energy drift by **>150×** (from `1.80%` down to `~0.01%`, audited in **Test 19**).
   - **8,192-Bin Cubic Hermite $r^2$ EAM-ZBL Spline** (`< 1e-11 eV` energy, `< 5e-9 eV/Å` force) + ZBL nuclear core down to `0.01 Å`.
   - **Exact Bussi-Donadio-Parrinello CSVR Canonical Thermostat** in rear heat bath (`300 K` target / `500 K` clamp).
   - **$C^\infty$-Smooth Fermi Electronic Stopping Onset** eliminating discontinuous force jumps at threshold energies.
2. **5-Minute (300.0 s = 9,000 Frames @ 30 FPS) Full-HD 1080p Multi-Angle & Multi-Zoom Documentary (`src/cinema.rs`):**
   - **Ch. 1 (`00:00–00:35`):** Full 3D crystal assembly → **2-Column Dual-Zoom Split** (Wide 3D Cutaway + 4× Macro `[001]` Channeling Zoom at 1:1 true radii).
   - **Ch. 2 (`00:35–02:15`):** All 5 physical reactions (20 s each) in **3-Column Simultaneous Multi-Angle & Multi-Zoom View** (Wide Isometric 3D Cutaway | Side `X-Z` Cross-Section | 3.2× Macro Live Ion-Tracking Zoom).
   - **Ch. 3 (`02:15–03:00`):** 60-Ion Continuous Plasma Shower in **2-Column Dual-Angle View** (3D Orbiting Cutaway + Top-Down `[001]` `CrN/FeN` Nucleation Map).
   - **Ch. 4 (`03:00–03:30`):** 2-Column Validation Audit.
   - **Ch. 5 (`03:30–04:00`):** **3-Column Angle Channeling Sync** (3D Beam | Live Beam-Eye Channeling View | Curves & Law).
   - **Ch. 6–7 (`04:00–05:00`):** 8D Closed-Loop L-SHADE Optimization & 800-Trial / 10k-Ensemble Grand Finale.
3. **3-Column Multi-Zoom 46,000-Atom Single-Ion Studio (`src/movie.rs`):** Full-Depth `0..41.3 nm` Side Overview | Close-Up 3D Cutaway 1:1 (`10.0 Å` bar) | Macro 2× Top-Down `[001]` Zoom (`5.0 Å` bar).
4. **4 Smart Semi-Auto Linked Workflows (`01` → `02` / `03` / `04`):** `auto` inputs fetch `locked_params.json` from `01`, and `04` auto-downloads `WF01 + WF02 + WF03` bundles for all 7 documentary chapters.
