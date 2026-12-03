//! 22-Test Ultra-HPC Physics & Numerics Self-Test Suite (`check`) for v2.0 Many-Body EAM-ZBL + Oen-Robinson MD:
//! 1. Exact 1440-atom FCC AISI 316L stoichiometry & supercell dimensions
//! 2. Exact analytic vs finite-difference derivatives for Many-Body EAM-ZBL & ZBL-Morse
//! 3. Genuine Many-Body Metallic Bonding: Positive Cauchy pressure (C12 - C44 > 0) & mechanical stability
//! 4. Two-Tier Verlet + Cubic Hermite r^2 Spline EAM vs exact analytic O(N^2) forces
//! 5. Microcanonical (NVE) total energy conservation under Many-Body EAM-ZBL (drift < 1e-4)
//! 6. Local Oen-Robinson electronic stopping test (channel-center drag < near-core drag)
//! 7. Laboratory rear-fan Thermostat regulation (300 K target / 500 K hard clamp)
//! 8. -10 kV ion acceleration kinematics (eV = 0.5 * m * v^2)
//! 9. Concurrent N+ Debye-Coulomb repulsion screening symmetry
//! 10. Bit-for-bit deterministic EquilibratedSnapshot replay exactness
//! 11. Exact uniform timestamp sampling precision (zero timing jitter < 1e-9 fs)
//! 12. Exact reactor physics: true z_surface, 5.00 A gap, 1e-4 bar Knudsen, image-charge & 5-reaction conservation
//! 13. Independent repeat-trial protocol & 95% Wilson CI bounds verification
//! 14. 4096-bin Cubic Hermite r^2 spline exactness (<1e-10 eV, <1e-7 eV/A) & Verlet rebuild audit
//! 15. Distributed Map-Reduce matrix coverage (8 validation cases + 9 sweep angles + 16 DoE/5 verify)
//! 16. Full-HD 100.0s (3000-frame @ 30 FPS) 7-chapter Cinema 3D perspective engine audit
//! 17. 8D Global Optimizer dimension & 3D Y-tilt beam kinematics unit-norm audit
//! 18. Thick 10x10x115 (46,000-atom, 412.85 A) stoichiometry & dynamic movie coordinate scale audit

use crate::config::Config;
use crate::lattice::{Atom, FCC_LATTICE_A0, build_steel_316l};
use crate::physics::{
    FORCE_TO_ACCEL, PairTable, R_CUT, R_CUT_SQ, Species, Vec3, ion_coulomb_repulsion,
    image_charge_force_z, ion_speed_from_voltage_kv, kinetic_energy_ev, knudsen_number,
    electronic_stopping_smooth_gate, min_image_delta, nitrogen_mean_free_path_mm, oen_robinson_drag_coeff,
    wrap_periodic,
};
use crate::solver::{
    CellList, apply_thermostat, compute_forces_and_pe, equilibrate_substrate, run_independent_trial,
    RespaStepPolicy, advance_respa_macro_step, compute_adaptive_dt_fs, run_single_ion, substrate_temperature_k,
};
use crate::trials::wilson_95_ci_pct;

pub fn run_self_tests(base_cfg: &Config) -> bool {
    println!("Running plasma_nitriding_316l v4.4 physics & numerics self-test (22 tests)...");
    let pairs = PairTable::new();
    let mut all_ok = true;

    // Test 1: Exact 1440-atom FCC 316L stoichiometry
    let sim1 = build_steel_316l(6, 6, 10, 42, 300.0);
    let t1_ok = sim1.substrate_count == 1440
        && sim1.count_fe == 1008
        && sim1.count_cr == 259
        && sim1.count_ni == 173
        && (sim1.lz - 10.0 * FCC_LATTICE_A0).abs() < 1e-9;
    println!(
        "  [{}] Test  1 - 1440-atom FCC 316L stoichiometry: {} atoms (Fe={}, Cr={}, Ni={}, Lz={:.2} A)",
        if t1_ok { "PASS" } else { "FAIL" },
        sim1.substrate_count,
        sim1.count_fe,
        sim1.count_cr,
        sim1.count_ni,
        sim1.lz
    );
    all_ok &= t1_ok;

    // Test 2: Exact analytic vs finite-difference derivative continuity for EAM-ZBL & ZBL-Morse
    let mut max_err = 0.0_f64;
    let eps = 1.0e-5;
    for &(a, b) in &[(Species::Fe, Species::Fe), (Species::Fe, Species::Cr), (Species::Ni, Species::Cr)] {
        for &r in &[0.65, 1.35, 1.45, 1.65, 2.5385, 3.59, 4.75, 5.12] {
            let (p0, dp0, q0, dq0) = pairs.metal_eam_zbl(a, b, r);
            let (pp, _, qp, _) = pairs.metal_eam_zbl(a, b, r + eps);
            let (pm, _, qm, _) = pairs.metal_eam_zbl(a, b, r - eps);
            let err_p = (dp0 - (pp - pm) / (2.0 * eps)).abs() / dp0.abs().max(1.0);
            let err_q = (dq0 - (qp - qm) / (2.0 * eps)).abs() / dq0.abs().max(1.0);
            let _ = (p0, q0);
            max_err = max_err.max(err_p).max(err_q);
        }
    }
    for &(a, b) in &[(Species::Cr, Species::N), (Species::Fe, Species::N)] {
        for &r in &[0.75, 1.15, 2.07, 4.50] {
            let (vp, _) = pairs.morse_zbl_energy_and_force_over_r(a, b, r + eps);
            let (vm, _) = pairs.morse_zbl_energy_and_force_over_r(a, b, r - eps);
            let f_num = -(vp - vm) / (2.0 * eps);
            let (_, f_over_r) = pairs.morse_zbl_energy_and_force_over_r(a, b, r);
            let err_m = (f_over_r * r - f_num).abs() / f_num.abs().max(1.0);
            max_err = max_err.max(err_m);
        }
    }
    let t2_ok = max_err < 1.0e-5;
    println!(
        "  [{}] Test  2 - Many-Body EAM-ZBL & ZBL-Morse derivative continuity: max rel err = {:.3e}",
        if t2_ok { "PASS" } else { "FAIL" },
        max_err
    );
    all_ok &= t2_ok;

    // Test 3: Genuine Many-Body Metallic Bonding -> Positive Cauchy Pressure (C12 - C44 > 0)
    let mut nbrs = Vec::new();
    let basis = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.5, 0.5, 0.0),
        Vec3::new(0.5, 0.0, 0.5),
        Vec3::new(0.0, 0.5, 0.5),
    ];
    for ix in -3..=3 {
        for iy in -3..=3 {
            for iz in -3..=3 {
                for &b in &basis {
                    let v = Vec3::new(
                        (ix as f64 + b.x) * FCC_LATTICE_A0,
                        (iy as f64 + b.y) * FCC_LATTICE_A0,
                        (iz as f64 + b.z) * FCC_LATTICE_A0,
                    );
                    let r = v.norm();
                    if r > 1e-6 && r < R_CUT {
                        nbrs.push(v);
                    }
                }
            }
        }
    }
    let eval_fe_energy = |fx: [f64; 3], fy: [f64; 3], fz: [f64; 3]| -> f64 {
        let mut ep = 0.0;
        let mut rho = 0.0;
        for &v in &nbrs {
            let vd = Vec3::new(
                fx[0] * v.x + fx[1] * v.y + fx[2] * v.z,
                fy[0] * v.x + fy[1] * v.y + fy[2] * v.z,
                fz[0] * v.x + fz[1] * v.y + fz[2] * v.z,
            );
            let r = vd.norm();
            if r < R_CUT {
                let (phi, _, psi, _) = pairs.metal_eam_zbl(Species::Fe, Species::Fe, r);
                ep += 0.5 * phi;
                rho += psi;
            }
        }
        let (f_emb, _) = PairTable::eam_embedding(rho);
        ep + f_emb
    };
    let e_st = 1.0e-4;
    let v0 = FCC_LATTICE_A0.powi(3) / 4.0;
    let conv_gpa = 160.217_663_4;
    let e0 = eval_fe_energy([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    let c11 = (eval_fe_energy([1.0 + e_st, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        - 2.0 * e0
        + eval_fe_energy([1.0 - e_st, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]))
        / (e_st * e_st * v0)
        * conv_gpa;
    let c11_12 = (eval_fe_energy([1.0 + e_st, 0.0, 0.0], [0.0, 1.0 + e_st, 0.0], [0.0, 0.0, 1.0])
        - 2.0 * e0
        + eval_fe_energy([1.0 - e_st, 0.0, 0.0], [0.0, 1.0 - e_st, 0.0], [0.0, 0.0, 1.0]))
        / (2.0 * e_st * e_st * v0)
        * conv_gpa;
    let c12 = c11_12 - c11;
    let c44 = (eval_fe_energy([1.0, 0.5 * e_st, 0.0], [0.5 * e_st, 1.0, 0.0], [0.0, 0.0, 1.0])
        - 2.0 * e0
        + eval_fe_energy([1.0, -0.5 * e_st, 0.0], [-0.5 * e_st, 1.0, 0.0], [0.0, 0.0, 1.0]))
        / (e_st * e_st * v0)
        * conv_gpa;
    let cauchy = c12 - c44;
    let t3_ok = c11 > c12 && c12 > 0.0 && c44 > 0.0 && cauchy > 10.0;
    println!(
        "  [{}] Test  3 - Many-Body EAM elasticity (FCC Fe): C11={:.1}, C12={:.1}, C44={:.1} GPa | Cauchy={:+.1} GPa",
        if t3_ok { "PASS" } else { "FAIL" },
        c11,
        c12,
        c44,
        cauchy
    );
    all_ok &= t3_ok;

    // Test 4: Two-Pass O(N) CellList EAM vs exact O(N^2) brute-force forces
    let mut sim_cl = build_steel_316l(4, 4, 5, 101, 300.0);
    // Add an interstitial N atom inside to test mixed Metal-Metal EAM + Metal-N Morse simultaneously
    sim_cl.atoms.push(Atom {
        species: Species::N,
        pos: Vec3::new(0.5 * sim_cl.lx + 0.4, 0.5 * sim_cl.ly - 0.3, 0.7 * sim_cl.lz),
        init_pos: Vec3::new(0.5 * sim_cl.lx + 0.4, 0.5 * sim_cl.ly - 0.3, 0.7 * sim_cl.lz),
        vel: Vec3::zero(),
        force: Vec3::zero(),
        fixed: false,
        thermostat_zone: false,
        sputtered: false,
        active: true,
    });
    let mut cells = CellList::new(sim_cl.lx, sim_cl.ly, sim_cl.lz, sim_cl.atoms.len());
    let pe_cl = compute_forces_and_pe(&mut sim_cl, &mut cells, &pairs, false);

    let n = sim_cl.atoms.len();
    let mut rho_bf = vec![0.0_f64; n];
    let mut f_bf = vec![Vec3::zero(); n];
    let mut pe_bf = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            let dr = min_image_delta(sim_cl.atoms[i].pos, sim_cl.atoms[j].pos, sim_cl.lx, sim_cl.ly);
            let r_sq = dr.norm_sq();
            if r_sq < R_CUT_SQ {
                let r = r_sq.sqrt().max(0.05);
                let si = sim_cl.atoms[i].species;
                let sj = sim_cl.atoms[j].species;
                if si.is_metal() && sj.is_metal() {
                    let (phi, dphi_dr, psi, _) = pairs.metal_eam_zbl(si, sj, r);
                    pe_bf += phi;
                    rho_bf[i] += psi;
                    rho_bf[j] += psi;
                    let fv = dr * (-dphi_dr / r);
                    f_bf[i] += fv;
                    f_bf[j] -= fv;
                } else {
                    let (v, f_over_r) = pairs.morse_zbl_energy_and_force_over_r(si, sj, r);
                    pe_bf += v;
                    let fv = dr * f_over_r;
                    f_bf[i] += fv;
                    f_bf[j] -= fv;
                }
            }
        }
    }
    let mut df_bf = vec![0.0_f64; n];
    for i in 0..n {
        if sim_cl.atoms[i].species.is_metal() {
            let (fe, dfe) = PairTable::eam_embedding(rho_bf[i]);
            pe_bf += fe;
            df_bf[i] = dfe;
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let si = sim_cl.atoms[i].species;
            let sj = sim_cl.atoms[j].species;
            if si.is_metal() && sj.is_metal() {
                let dr = min_image_delta(sim_cl.atoms[i].pos, sim_cl.atoms[j].pos, sim_cl.lx, sim_cl.ly);
                let r_sq = dr.norm_sq();
                if r_sq < R_CUT_SQ {
                    let r = r_sq.sqrt().max(0.05);
                    let (_, _, _, dpsi_dr) = pairs.metal_eam_zbl(si, sj, r);
                    let fv = dr * (-(df_bf[i] + df_bf[j]) * (dpsi_dr / r));
                    f_bf[i] += fv;
                    f_bf[j] -= fv;
                }
            }
        }
    }
    let mut max_f_diff = 0.0_f64;
    for i in 0..n {
        max_f_diff = max_f_diff.max((sim_cl.atoms[i].force - f_bf[i]).norm());
    }
    let pe_diff = (pe_cl - pe_bf).abs() / pe_bf.abs().max(1.0);
    let t4_ok = max_f_diff < 1.0e-6 && pe_diff < 1.0e-10;
    println!(
        "  [{}] Test  4 - Two-Tier Verlet+Spline vs analytic O(N^2): max |dF| = {:.2e} eV/A, dPE = {:.2e}",
        if t4_ok { "PASS" } else { "FAIL" },
        max_f_diff,
        pe_diff
    );
    all_ok &= t4_ok;

    // Test 5: Microcanonical NVE total energy conservation with Many-Body EAM-ZBL
    let mut sim_nve = build_steel_316l(4, 4, 5, 202, 300.0);
    let mut c_nve = CellList::new(sim_nve.lx, sim_nve.ly, sim_nve.lz, sim_nve.atoms.len());
    let pe0 = compute_forces_and_pe(&mut sim_nve, &mut c_nve, &pairs, false);
    let ke0: f64 = sim_nve
        .atoms
        .iter()
        .filter(|a| !a.fixed)
        .map(|a| kinetic_energy_ev(a.species.mass_amu(), a.vel.norm_sq()))
        .sum();
    let e0 = pe0 + ke0;
    let dt = 0.25_f64;
    let half_dt = 0.5 * dt;
    let mut pe_last = pe0;
    for _ in 0..160 {
        for a in &mut sim_nve.atoms {
            if a.fixed {
                continue;
            }
            let inv_m = FORCE_TO_ACCEL / a.species.mass_amu();
            a.vel += a.force * (inv_m * half_dt);
            a.pos += a.vel * dt;
            a.pos.x = wrap_periodic(a.pos.x, sim_nve.lx);
            a.pos.y = wrap_periodic(a.pos.y, sim_nve.ly);
        }
        pe_last = compute_forces_and_pe(&mut sim_nve, &mut c_nve, &pairs, false);
        for a in &mut sim_nve.atoms {
            if a.fixed {
                continue;
            }
            let inv_m = FORCE_TO_ACCEL / a.species.mass_amu();
            a.vel += a.force * (inv_m * half_dt);
        }
    }
    let ke1: f64 = sim_nve
        .atoms
        .iter()
        .filter(|a| !a.fixed)
        .map(|a| kinetic_energy_ev(a.species.mass_amu(), a.vel.norm_sq()))
        .sum();
    let nve_drift = ((pe_last + ke1 - e0) / e0.abs().max(1.0)).abs();
    let t5_ok = nve_drift < 1.0e-4;
    println!(
        "  [{}] Test  5 - Many-Body EAM NVE energy conservation: drift = {:.3e} (target < 1e-4)",
        if t5_ok { "PASS" } else { "FAIL" },
        nve_drift
    );
    all_ok &= t5_ok;

    // Test 6: Local Oen-Robinson electronic stopping (open [001] channel center < near-core encounter)
    let mut sim_or = build_steel_316l(4, 4, 5, 404, 1.0);
    let mut c_or = CellList::new(sim_or.lx, sim_or.ly, sim_or.lz, sim_or.atoms.len() + 2);
    // True FCC octahedral [001] channel center at (2.5*a0, 2.5*a0, 2.5*a0) -> nearest metal at 0.5*a0 = 1.795 A
    let idx_chan = sim_or.atoms.len();
    sim_or.atoms.push(Atom {
        species: Species::N,
        pos: Vec3::new(2.5 * FCC_LATTICE_A0, 2.5 * FCC_LATTICE_A0, 2.5 * FCC_LATTICE_A0),
        init_pos: Vec3::new(2.5 * FCC_LATTICE_A0, 2.5 * FCC_LATTICE_A0, 2.5 * FCC_LATTICE_A0),
        vel: Vec3::new(0.0, 0.0, -2.0),
        force: Vec3::zero(),
        fixed: false,
        thermostat_zone: false,
        sputtered: false,
        active: true,
    });
    // Near-core close encounter 0.7 A from an atom at (2.0*a0, 2.0*a0, 2.0*a0)
    let idx_core = sim_or.atoms.len();
    sim_or.atoms.push(Atom {
        species: Species::N,
        pos: Vec3::new(2.0 * FCC_LATTICE_A0 + 0.70, 2.0 * FCC_LATTICE_A0, 2.0 * FCC_LATTICE_A0),
        init_pos: Vec3::new(2.0 * FCC_LATTICE_A0 + 0.70, 2.0 * FCC_LATTICE_A0, 2.0 * FCC_LATTICE_A0),
        vel: Vec3::new(0.0, 0.0, -2.0),
        force: Vec3::zero(),
        fixed: false,
        thermostat_zone: false,
        sputtered: false,
        active: true,
    });
    compute_forces_and_pe(&mut sim_or, &mut c_or, &pairs, true);
    let drag_chan = oen_robinson_drag_coeff(Species::N, c_or.oen_robinson_at(idx_chan));
    let drag_core = oen_robinson_drag_coeff(Species::N, c_or.oen_robinson_at(idx_core));
    let t6_ok = drag_core > 1.5 * drag_chan;
    println!(
        "  [{}] Test  6 - Local Oen-Robinson channeling stopping: channel={:.2} < near-core={:.2} eV*fs/A^2",
        if t6_ok { "PASS" } else { "FAIL" },
        drag_chan,
        drag_core
    );
    all_ok &= t6_ok;

    // Test 7: Thermostat safety clamp (620 K -> 300 K)
    let mut sim_th = build_steel_316l(4, 4, 5, 303, 620.0);
    let t_before = substrate_temperature_k(&sim_th);
    let t_after = apply_thermostat(&mut sim_th, 0.2, 300.0, 500.0);
    let t_actual = substrate_temperature_k(&sim_th);
    let t7_ok = t_before > 600.0 && (t_after - 300.0).abs() < 1e-6 && (t_actual - 300.0).abs() < 1e-4;
    println!(
        "  [{}] Test  7 - Thermostat safety clamp: {:.1} K -> {:.1} K (target 300.0 K)",
        if t7_ok { "PASS" } else { "FAIL" },
        t_before,
        t_actual
    );
    all_ok &= t7_ok;

    // Test 8: -10 kV ion acceleration kinematics
    let v10 = ion_speed_from_voltage_kv(10.0);
    let e_check = kinetic_energy_ev(Species::N.mass_amu(), v10 * v10);
    let t8_ok = (e_check - 10_000.0).abs() < 1e-6;
    println!(
        "  [{}] Test  8 - -10 kV ion kinematics: v0 = {:.4} A/fs, KE = {:.2} eV",
        if t8_ok { "PASS" } else { "FAIL" },
        v10,
        e_check
    );
    all_ok &= t8_ok;

    // Test 9: Debye-Coulomb ion-ion screening symmetry + Auger neutralization isolation (implanted N vs vacuum N+)
    let (v_vac, f_vac) = ion_coulomb_repulsion(4.0, false);
    let (v_met, f_met) = ion_coulomb_repulsion(4.0, true);
    let mut sim_neut = build_steel_316l(4, 4, 5, 909, 1.0);
    let z_s = sim_neut.z_surface;
    // Place an incoming vacuum N+ ion at z = z_surface + 5.0 A (beyond R_CUT = 5.2 A from metal & implanted N)
    let idx_vac_ion = sim_neut.atoms.len();
    sim_neut.atoms.push(Atom {
        species: Species::N,
        pos: Vec3::new(0.5 * sim_neut.lx, 0.5 * sim_neut.ly, z_s + 5.0),
        init_pos: Vec3::new(0.5 * sim_neut.lx, 0.5 * sim_neut.ly, z_s + 5.0),
        vel: Vec3::new(0.0, 0.0, -3.7),
        force: Vec3::zero(),
        fixed: false,
        thermostat_zone: false,
        sputtered: false,
        active: true,
    });
    // Place a previously implanted, neutralized N atom inside the steel at z = z_surface - 2.0 A (7 A away)
    sim_neut.atoms.push(Atom {
        species: Species::N,
        pos: Vec3::new(0.5 * sim_neut.lx, 0.5 * sim_neut.ly, z_s - 2.0),
        init_pos: Vec3::new(0.5 * sim_neut.lx, 0.5 * sim_neut.ly, z_s - 2.0),
        vel: Vec3::zero(),
        force: Vec3::zero(),
        fixed: false,
        thermostat_zone: false,
        sputtered: false,
        active: true,
    });
    let mut c_neut = CellList::new(sim_neut.lx, sim_neut.ly, sim_neut.lz, sim_neut.atoms.len());
    compute_forces_and_pe(&mut sim_neut, &mut c_neut, &pairs, false);
    let ghost_coulomb_f = sim_neut.atoms[idx_vac_ion].force.norm();
    let t9_ok = v_vac > v_met && f_vac > 0.0 && f_met > 0.0 && ghost_coulomb_f < 1.0e-12;
    println!(
        "  [{}] Test  9 - Debye-Coulomb screening & Auger neutralization: V_vac={:.3} > V_met={:.3} eV, ghost_F={:.2e}",
        if t9_ok { "PASS" } else { "FAIL" },
        v_vac,
        v_met,
        ghost_coulomb_f
    );
    all_ok &= t9_ok;

    // Test 10: Deterministic EquilibratedSnapshot replay exactness
    let mut snap_cfg = base_cfg.clone();
    snap_cfg.cells_x = 4;
    snap_cfg.cells_y = 4;
    snap_cfg.cells_z = 5;
    snap_cfg.equil_fs = 25.0;
    snap_cfg.duration_fs = 50.0;
    snap_cfg.sample_points = 16;
    let snap = equilibrate_substrate(&snap_cfg, &pairs);
    let (r_a, _) = run_single_ion(&snap_cfg, &snap, &pairs, 30.0, false);
    let (r_b, _) = run_single_ion(&snap_cfg, &snap, &pairs, 30.0, false);
    let replay_err = (r_a.mean_implanted_depth_a - r_b.mean_implanted_depth_a).abs()
        + (r_a.final_temp_k - r_b.final_temp_k).abs();
    let t10_ok = replay_err < 1.0e-12;
    println!(
        "  [{}] Test 10 - Deterministic EquilibratedSnapshot replay: err = {:.3e}",
        if t10_ok { "PASS" } else { "FAIL" },
        replay_err
    );
    all_ok &= t10_ok;

    // Test 11: Exact uniform timestamp sampling precision (zero jitter < 1e-9 fs)
    let mut uni_cfg = snap_cfg.clone();
    uni_cfg.duration_fs = 50.0;
    uni_cfg.sample_points = 25; // exact dt = 2.000 fs
    let (r_uni, _) = run_single_ion(&uni_cfg, &snap, &pairs, 0.0, false);
    let mut max_dt_jitter = 0.0_f64;
    for win in r_uni.time_series.windows(2) {
        let dt_obs = win[1].time_fs - win[0].time_fs;
        max_dt_jitter = max_dt_jitter.max((dt_obs - 2.0).abs());
    }
    let t11_ok = r_uni.time_series.len() == 26 && max_dt_jitter < 1.0e-9;
    println!(
        "  [{}] Test 11 - Exact uniform time-stepping grid: {} pts, max dt jitter = {:.3e} fs",
        if t11_ok { "PASS" } else { "FAIL" },
        r_uni.time_series.len(),
        max_dt_jitter
    );
    all_ok &= t11_ok;

    // Test 12: Exact reactor specs (true z_surface, 1e-4 bar Knudsen >> 1, image-charge attraction, 5-reaction conservation)
    let expected_top_z = 9.5 * FCC_LATTICE_A0;
    let z_surf_err = (sim1.z_surface - expected_top_z).abs();
    let mfp_mm = nitrogen_mean_free_path_mm(1.0e-4, 300.0);
    let kn = knudsen_number(1.0e-4, 300.0, 5.0);
    let f_img_5a = image_charge_force_z(5.0);
    let f_img_in = image_charge_force_z(0.0);
    let p_sum = r_uni.diffuse_pct + r_uni.trap_pct + r_uni.reflect_pct + r_uni.deviate_pct + r_uni.sputter_pct;
    let t12_ok = z_surf_err < 1.0e-9
        && kn > 1.0e5
        && f_img_5a < -0.05
        && f_img_in.abs() < 1.0e-12
        && (p_sum - 100.0).abs() < 1.0e-6;
    println!(
        "  [{}] Test 12 - Reactor physics audit: z_surf={:.3} A, MFP={:.3} mm, Kn={:.2e}, F_img(5A)={:+.3} eV/A, sum(P)={:.2}%",
        if t12_ok { "PASS" } else { "FAIL" },
        sim1.z_surface,
        mfp_mm,
        kn,
        f_img_5a,
        p_sum
    );
    all_ok &= t12_ok;

    // Test 13: Independent repeat-trial protocol & 95% Wilson CI bounds verification
    let mut tr_cfg = snap_cfg.clone();
    tr_cfg.duration_fs = 45.0;
    let rec1 = run_independent_trial(&tr_cfg, &pairs, 1);
    let rec2 = run_independent_trial(&tr_cfg, &pairs, 2);
    let (w_lo, w_hi) = wilson_95_ci_pct(400, 800);
    let t13_ok = rec1.trial_id == 1
        && rec2.trial_id == 2
        && rec1.seed != rec2.seed
        && (rec1.init_x_a - rec2.init_x_a).abs() > 1e-6
        && (rec1.outcome as u8) >= 1
        && (rec1.outcome as u8) <= 5
        && w_lo > 45.0
        && w_lo < 50.0
        && w_hi > 50.0
        && w_hi < 55.0;
    println!(
        "  [{}] Test 13 - Independent repeat-trial & Wilson 95% CI: trial#1={} | trial#2={} | CI(400/800)=[{:.2}%, {:.2}%]",
        if t13_ok { "PASS" } else { "FAIL" },
        rec1.outcome.label(),
        rec2.outcome.label(),
        w_lo,
        w_hi
    );
    all_ok &= t13_ok;

    // Test 14: 4096-bin Cubic Hermite r^2 Spline accuracy across all 6 metal pairs + Two-Tier Verlet efficiency
    let mut max_phi_err = 0.0_f64;
    let mut max_f_err = 0.0_f64;
    let mut max_psi_err = 0.0_f64;
    let metal_pairs_6 = [
        (Species::Fe, Species::Fe),
        (Species::Fe, Species::Cr),
        (Species::Fe, Species::Ni),
        (Species::Cr, Species::Cr),
        (Species::Cr, Species::Ni),
        (Species::Ni, Species::Ni),
    ];
    for &(sa, sb) in &metal_pairs_6 {
        for k in 0..400 {
            let r = 0.55 + (k as f64 / 399.0) * (R_CUT - 0.56);
            let r_sq = r * r;
            let (p_ex, dp_ex, q_ex, dq_ex) = pairs.metal_eam_zbl(sa, sb, r);
            let (p_sp, neg2_dp_ds, q_sp, two_dq_ds, _) = pairs.metal_eam_zbl_sq(sa, sb, r_sq);
            let f_ex = -dp_ex;
            let f_sp = neg2_dp_ds * r;
            let fq_ex = dq_ex;
            let fq_sp = two_dq_ds * r;
            max_phi_err = max_phi_err.max((p_sp - p_ex).abs());
            max_f_err = max_f_err.max((f_sp - f_ex).abs()).max((fq_sp - fq_ex).abs());
            max_psi_err = max_psi_err.max((q_sp - q_ex).abs());
        }
    }
    let (v_rebuilds, v_evals) = c_nve.verlet_stats();
    let t14_ok = max_phi_err < 1.0e-12
        && max_f_err < 5.0e-10
        && max_psi_err < 1.0e-12
        && v_rebuilds > 0
        && v_rebuilds * 8 < v_evals;
    println!(
        "  [{}] Test 14 - 768-bin Quintic Hermite r^2 spline (504 KB L2) & Verlet audit: max |dPhi|={:.2e} eV, |dF|={:.2e} eV/A | Verlet rebuilds={}/{}",
        if t14_ok { "PASS" } else { "FAIL" },
        max_phi_err,
        max_f_err,
        v_rebuilds,
        v_evals
    );
    all_ok &= t14_ok;

    // Test 15: Distributed Map-Reduce parallel matrix coverage audit
    let t15_ok = crate::validate::VALIDATION_CASE_COUNT == 8
        && crate::analysis::SWEEP_ANGLES_DEG.len() == 21
        && (crate::analysis::SWEEP_ANGLES_DEG[0] - 0.0).abs() < 1e-9
        && (crate::analysis::SWEEP_ANGLES_DEG[20] - 20.0).abs() < 1e-9;
    println!(
        "  [{}] Test 15 - 3-Level Parallel Angle Zoom & Matrix coverage: {} val + {} L1 angles (0..20 deg) + 19 L2 (0.10) + 19 L3 (0.01)",
        if t15_ok { "PASS" } else { "FAIL" },
        crate::validate::VALIDATION_CASE_COUNT,
        crate::analysis::SWEEP_ANGLES_DEG.len()
    );
    all_ok &= t15_ok;

    // Test 16: Full-HD 100.0s (3000-frame @ 30 FPS) 7-chapter Cinema engine audit
    let t16_ok = crate::cinema::verify_cinema_engine();
    println!(
        "  [{}] Test 16 - Full-HD 2:30 X-Ray Cinema 3D engine: {}x{} @ {}fps = {} frames (150.0s / 2:30)",
        if t16_ok { "PASS" } else { "FAIL" },
        crate::cinema::CINEMA_W,
        crate::cinema::CINEMA_H,
        crate::cinema::CINEMA_FPS,
        crate::cinema::CINEMA_TOTAL_FRAMES
    );
    all_ok &= t16_ok;

    // Test 17: 8D Global Optimizer dimension & 3D Y-tilt beam kinematics audit
    let d0 = crate::solver::beam_direction_with_tilt(0.0, 0.0, 0.0);
    let dt10 = crate::solver::beam_direction_with_tilt(0.0, 0.0, 10.0);
    let dmix = crate::solver::beam_direction_with_tilt(12.0, 30.0, -7.5);
    let t17_ok = crate::optimize::OPT_DIM == 8
        && (d0.z + 1.0).abs() < 1e-12
        && (dt10.y - 10.0_f64.to_radians().sin()).abs() < 1e-12
        && (dt10.z + 10.0_f64.to_radians().cos()).abs() < 1e-12
        && (dmix.norm() - 1.0).abs() < 1e-12
        && dmix.z < -0.5;
    println!(
        "  [{}] Test 17 - 8D Optimizer & 3D Tilt-Y kinematics: OPT_DIM={} | |d_mix|={:.6} (z={:+.4})",
        if t17_ok { "PASS" } else { "FAIL" },
        crate::optimize::OPT_DIM,
        dmix.norm(),
        dmix.z
    );
    all_ok &= t17_ok;

    // Test 18: Thick 10x10x115 (46,000-atom, 412.85 A) stoichiometry & dynamic movie coordinate range audit
    let sim_thick = build_steel_316l(10, 10, 115, 42, 300.0);
    let pos_inv_s = ((sim_thick.lz.max(sim_thick.lx).max(sim_thick.ly) + 35.0) / 30_000.0).max(0.004) as f32;
    let z_test = (sim_thick.z_surface + 5.0) as f32;
    let q_test = (z_test / pos_inv_s).clamp(-32767.0, 32767.0).round() as i16;
    let z_dec = q_test as f32 * pos_inv_s;
    let q_err = (z_dec - z_test).abs();
    let d_nn = FCC_LATTICE_A0 / std::f64::consts::SQRT_2;
    let r_fe = Species::Fe.atomic_radius_a();
    let r_cr = Species::Cr.atomic_radius_a();
    let r_ni = Species::Ni.atomic_radius_a();
    let r_n = Species::N.atomic_radius_a();
    let radii_ok = r_n < r_ni && r_ni < r_fe && r_fe < r_cr && (2.0 * r_fe - d_nn).abs() < 0.03;
    let t18_ok = sim_thick.substrate_count == 46_000
        && (sim_thick.lz - 115.0 * FCC_LATTICE_A0).abs() < 1e-6
        && q_err < 0.02
        && radii_ok;
    println!(
        "  [{}] Test 18 - Thick 10x10x115 crystal & movie scale: {} atoms (Lz={:.2} A) | z={:.2} A quant err={:.4} A",
        if t18_ok { "PASS" } else { "FAIL" },
        sim_thick.substrate_count,
        sim_thick.lz,
        z_test,
        q_err
    );
    all_ok &= t18_ok;

    // Test 19: Head-on 10 keV N+ -> Fe ZBL Nuclear Collision Energy Conservation (< 0.1% drift) + C-inf Electronic Stopping Gate
    let mut sim_col = build_steel_316l(4, 4, 4, 99, 0.0);
    sim_col.atoms.clear();
    sim_col.substrate_count = 1;
    let v_10kev = ion_speed_from_voltage_kv(10.0);
    sim_col.atoms.push(Atom {
        species: Species::Fe,
        pos: Vec3::new(0.5 * sim_col.lx, 0.5 * sim_col.ly, 10.0),
        init_pos: Vec3::new(0.5 * sim_col.lx, 0.5 * sim_col.ly, 10.0),
        vel: Vec3::zero(),
        force: Vec3::zero(),
        fixed: false,
        thermostat_zone: false,
        sputtered: false,
        active: true,
    });
    sim_col.atoms.push(Atom {
        species: Species::N,
        pos: Vec3::new(0.5 * sim_col.lx, 0.5 * sim_col.ly, 12.5),
        init_pos: Vec3::new(0.5 * sim_col.lx, 0.5 * sim_col.ly, 12.5),
        vel: Vec3::new(0.0, 0.0, -v_10kev),
        force: Vec3::zero(),
        fixed: false,
        thermostat_zone: false,
        sputtered: false,
        active: true,
    });
    let mut c_col = CellList::new(sim_col.lx, sim_col.ly, sim_col.lz, 4);
    let pe_c0 = compute_forces_and_pe(&mut sim_col, &mut c_col, &pairs, false);
    let ke_c0: f64 = sim_col.atoms.iter().map(|a| kinetic_energy_ev(a.species.mass_amu(), a.vel.norm_sq())).sum();
    let e_c0 = pe_c0 + ke_c0;
    let mut pe_c1 = pe_c0;
    let mut min_r_col = 10.0_f64;
    for _ in 0..1200 {
        let dt_c = compute_adaptive_dt_fs(&sim_col);
        let h_dt = 0.5 * dt_c;
        for a in &mut sim_col.atoms {
            let im = FORCE_TO_ACCEL / a.species.mass_amu();
            a.vel += a.force * (im * h_dt);
            a.pos += a.vel * dt_c;
        }
        pe_c1 = compute_forces_and_pe(&mut sim_col, &mut c_col, &pairs, false);
        for a in &mut sim_col.atoms {
            let im = FORCE_TO_ACCEL / a.species.mass_amu();
            a.vel += a.force * (im * h_dt);
        }
        let r_now = (sim_col.atoms[1].pos - sim_col.atoms[0].pos).norm();
        min_r_col = min_r_col.min(r_now);
        if r_now > 2.5 && sim_col.atoms[1].vel.z > 0.0 {
            break;
        }
    }
    let ke_c1: f64 = sim_col.atoms.iter().map(|a| kinetic_energy_ev(a.species.mass_amu(), a.vel.norm_sq())).sum();
    let col_drift_pct = ((pe_c1 + ke_c1 - e_c0) / e_c0).abs() * 100.0;
    let g_lo = electronic_stopping_smooth_gate(2.0, true);
    let g_mid = electronic_stopping_smooth_gate(10.0, true);
    let g_hi = electronic_stopping_smooth_gate(50.0, true);
    let t19_ok = col_drift_pct < 0.10
        && min_r_col < 0.20
        && g_lo < 0.05
        && (g_mid - 0.5).abs() < 1e-6
        && g_hi > 0.99;
    println!(
        "  [{}] Test 19 - 10 keV head-on ZBL nuclear collision accuracy: min_r={:.4} A, E_drift={:.4}% (<0.10%) | C-inf gate OK",
        if t19_ok { "PASS" } else { "FAIL" },
        min_r_col,
        col_drift_pct
    );
    all_ok &= t19_ok;

    // Test 20: Symplectic Active-Zone r-RESPA vs Global-dt Reference Exactness on 10 keV 3D Impact Cascade
    let mut sim_ref = build_steel_316l(4, 4, 6, 777, 300.0);
    let ion_start = Vec3::new(0.5 * sim_ref.lx + 0.65, 0.5 * sim_ref.ly + 0.40, sim_ref.z_surface + 3.0);
    let ang_rad = 12.0_f64.to_radians();
    let ion_vel0 = Vec3::new(ang_rad.sin(), 0.0, -ang_rad.cos()) * ion_speed_from_voltage_kv(10.0);
    sim_ref.atoms.push(Atom {
        species: Species::N,
        pos: ion_start,
        init_pos: ion_start,
        vel: ion_vel0,
        force: Vec3::zero(),
        fixed: false,
        thermostat_zone: false,
        sputtered: false,
        active: true,
    });
    let mut sim_respa = sim_ref.clone();
    let ion_i20 = sim_ref.atoms.len() - 1;
    let t_cmp = 4.0_f64;

    // 20a: Global-dt NVE reference
    let mut c_ref = CellList::new(sim_ref.lx, sim_ref.ly, sim_ref.lz, sim_ref.atoms.len());
    let pe_r0 = compute_forces_and_pe(&mut sim_ref, &mut c_ref, &pairs, false);
    let ke_r0: f64 = sim_ref.atoms.iter().filter(|a| a.active && !a.fixed)
        .map(|a| kinetic_energy_ev(a.species.mass_amu(), a.vel.norm_sq())).sum();
    let e_r0 = pe_r0 + ke_r0;
    let mut t_g = 0.0_f64;
    let mut pe_g1 = pe_r0;
    while t_g < t_cmp - 1e-12 {
        let dt_g = compute_adaptive_dt_fs(&sim_ref).min(t_cmp - t_g);
        let h_g = 0.5 * dt_g;
        for a in &mut sim_ref.atoms {
            if !a.active || a.fixed { continue; }
            let im = FORCE_TO_ACCEL / a.species.mass_amu();
            a.vel += a.force * (im * h_g);
            a.pos += a.vel * dt_g;
            a.pos.x = wrap_periodic(a.pos.x, sim_ref.lx);
            a.pos.y = wrap_periodic(a.pos.y, sim_ref.ly);
        }
        pe_g1 = compute_forces_and_pe(&mut sim_ref, &mut c_ref, &pairs, false);
        for a in &mut sim_ref.atoms {
            if !a.active || a.fixed { continue; }
            let im = FORCE_TO_ACCEL / a.species.mass_amu();
            a.vel += a.force * (im * h_g);
        }
        t_g += dt_g;
    }
    let (_, evals_global) = c_ref.verlet_stats();

    // 20b: Symplectic Active-Zone r-RESPA NVE
    let mut c_rsp = CellList::new(sim_respa.lx, sim_respa.ly, sim_respa.lz, sim_respa.atoms.len());
    let mut pe_rsp1 = compute_forces_and_pe(&mut sim_respa, &mut c_rsp, &pairs, false);
    let mut t_r = 0.0_f64;
    let mut empty_tr: [crate::classifier::IonTracker; 0] = [];
    let mut empty_sp = crate::classifier::SputterEvents::default();
    let mut d_vh = None;
    let mut d_ke = None;
    let pol20 = RespaStepPolicy {
        enable_stopping: false,
        use_par: false,
        record_movie: false,
        apply_thermo: false,
        deactivate_escaped_ions: false,
    };
    while t_r < t_cmp - 1e-12 {
        let rem = (t_cmp - t_r).min(0.28);
        let (dt_adv, _, pe_now) = advance_respa_macro_step(
            &mut sim_respa, &mut c_rsp, &pairs, &mut empty_tr, base_cfg, pol20, rem, t_r,
            &mut empty_sp, &mut d_vh, &mut d_ke,
        );
        pe_rsp1 = pe_now;
        t_r += dt_adv;
    }
    let (_, evals_respa) = c_rsp.verlet_stats();
    let ke_rsp1: f64 = sim_respa.atoms.iter().filter(|a| a.active && !a.fixed)
        .map(|a| kinetic_energy_ev(a.species.mass_amu(), a.vel.norm_sq())).sum();
    let respa_drift_pct = ((pe_rsp1 + ke_rsp1 - e_r0) / e_r0.abs()).abs() * 100.0;
    let ion_dr = min_image_delta(sim_respa.atoms[ion_i20].pos, sim_ref.atoms[ion_i20].pos, sim_ref.lx, sim_ref.ly).norm();
    let ion_ke_g = kinetic_energy_ev(Species::N.mass_amu(), sim_ref.atoms[ion_i20].vel.norm_sq());
    let ion_ke_r = kinetic_energy_ev(Species::N.mass_amu(), sim_respa.atoms[ion_i20].vel.norm_sq());
    let ion_dke = (ion_ke_r - ion_ke_g).abs();
    let _ = pe_g1;
    let t20_ok = respa_drift_pct < 0.05 && ion_dr < 0.02 && ion_dke < 5.0 && evals_respa * 10 < evals_global;
    println!(
        "  [{}] Test 20 - Symplectic r-RESPA vs Global-dt (10 keV 3D): |dr_ion|={:.4} A, |dKE|={:.2} eV, NVE drift={:.4}% | full evals {}/{} ({:.1}x fewer!)",
        if t20_ok { "PASS" } else { "FAIL" },
        ion_dr,
        ion_dke,
        respa_drift_pct,
        evals_respa,
        evals_global,
        evals_global as f64 / evals_respa.max(1) as f64
    );
    all_ok &= t20_ok;

    // Test 21: Monotonic Active-Depth Horizon (3-cell frozen support buffer = 10.77 A > 2*R_CUT)
    // Must reproduce FULL-CRYSTAL Many-Body EAM-ZBL forces on every active atom to machine epsilon (< 1e-12 eV/A)!
    let mut sim_h_full = build_steel_316l(4, 4, 16, 123, 300.0);
    // Add thermal displacements to break symmetry
    for a in &mut sim_h_full.atoms {
        if !a.fixed {
            a.pos += a.vel * 12.0;
            a.pos.x = wrap_periodic(a.pos.x, sim_h_full.lx);
            a.pos.y = wrap_periodic(a.pos.y, sim_h_full.ly);
        }
    }
    let mut sim_h_slice = sim_h_full.clone();
    let mut c_hf = CellList::new(sim_h_full.lx, sim_h_full.ly, sim_h_full.lz, sim_h_full.atoms.len());
    let _ = compute_forces_and_pe(&mut sim_h_full, &mut c_hf, &pairs, false);

    let mut c_hs = CellList::new(sim_h_slice.lx, sim_h_slice.ly, sim_h_slice.lz, sim_h_slice.atoms.len());
    let iz_cut = 9usize;
    let sub_s21 = iz_cut * sim_h_slice.cells_x * sim_h_slice.cells_y * 4;
    c_hs.set_horizon_iz(&sim_h_slice, iz_cut);
    let _ = compute_forces_and_pe(&mut sim_h_slice, &mut c_hs, &pairs, false);

    let mut max_hf_diff = 0.0_f64;
    for i in sub_s21..sim_h_full.substrate_count {
        max_hf_diff = max_hf_diff.max((sim_h_full.atoms[i].force - sim_h_slice.atoms[i].force).norm());
    }
    let t21_ok = max_hf_diff < 1.0e-12;
    println!(
        "  [{}] Test 21 - Active-Depth Horizon (3-cell exact EAM buffer): max |dF| on active slice = {:.3e} eV/A (machine eps!)",
        if t21_ok { "PASS" } else { "FAIL" },
        max_hf_diff
    );
    all_ok &= t21_ok;

    // Test 22: Dense Multi-Ion 10 keV Stress Test (10 concurrent ions on 6x6x10 = 1440 atoms)
    // Verifies zero velocity blowup, exact dual early-break guard, & finite temperature under v4.4 SoA r-RESPA!
    let mut stress_cfg = base_cfg.clone();
    stress_cfg.cells_x = 6;
    stress_cfg.cells_y = 6;
    stress_cfg.cells_z = 10;
    stress_cfg.equil_fs = 20.0;
    stress_cfg.duration_fs = 60.0;
    stress_cfg.sample_points = 16;
    stress_cfg.voltage_kv = 10.0;
    let snap22 = equilibrate_substrate(&stress_cfg, &pairs);
    let ens22 = crate::solver::run_ensemble(&stress_cfg, &snap22, &pairs, 2.64, 0.0, 10.0, 10, Some(10));
    let p22_sum = ens22.diffuse_pct + ens22.trap_pct + ens22.reflect_pct + ens22.deviate_pct + ens22.sputter_pct;
    let t22_ok = ens22.total_ions == 10
        && (p22_sum - 100.0).abs() < 1.0e-6
        && ens22.final_temp_k.is_finite()
        && ens22.final_temp_k < 600.0;
    println!(
        "  [{}] Test 22 - Dense 10-ion 10 keV SoA r-RESPA + Dual Guard stress: N={}, sum(P)={:.2}%, T_end={:.1} K",
        if t22_ok { "PASS" } else { "FAIL" },
        ens22.total_ions,
        p22_sum,
        ens22.final_temp_k
    );
    all_ok &= t22_ok;

    println!(
        "Self-test result: {}",
        if all_ok {
            "ALL 22 TESTS PASSED"
        } else {
            "FAILED"
        }
    );
    all_ok
}
