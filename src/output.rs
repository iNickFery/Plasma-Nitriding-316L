//! Structured CSV writers, depth-profile & cumulative-dose exports, and journal-grade summary report.

use crate::analysis::SweepReport;
use crate::classifier::{DEPTH_BINS, DoseReport, EnsembleSummary};
use crate::config::Config;
use crate::physics::{arrhenius_diffusivity_cm2_s, gas_number_density_m3, knudsen_number, nitrogen_mean_free_path_mm};
use std::fs::File;
use std::io::{BufWriter, Result as IoResult, Write};

pub fn write_timeseries_csv(path: &str, summary: &EnsembleSummary) -> IoResult<()> {
    let mut f = BufWriter::new(File::create(path)?);
    writeln!(
        f,
        "time_fs,diffuse_count,trap_count,reflect_count,deviate_count,sputter_count,in_flight_count,diffuse_pct,trap_pct,reflect_pct,deviate_pct,sputter_pct,avg_temp_k,avg_ion_depth_a,avg_ion_energy_ev"
    )?;
    let denom = summary.total_ions.max(1) as f64;
    for pt in &summary.time_series {
        writeln!(
            f,
            "{:.3},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.3},{:.2}",
            pt.time_fs,
            pt.diffuse_count,
            pt.trap_count,
            pt.reflect_count,
            pt.deviate_count,
            pt.sputter_count,
            pt.in_flight_count,
            100.0 * pt.diffuse_count as f64 / denom,
            100.0 * pt.trap_count as f64 / denom,
            100.0 * pt.reflect_count as f64 / denom,
            100.0 * pt.deviate_count as f64 / denom,
            100.0 * pt.sputter_count as f64 / denom,
            pt.avg_temp_k,
            pt.avg_ion_depth_a,
            pt.avg_ion_energy_ev
        )?;
    }
    Ok(())
}

pub fn write_probabilities_and_depth_csv(dir: &str, ens: &EnsembleSummary) -> IoResult<()> {
    let mut f1 = BufWriter::new(File::create(format!("{dir}/ensemble_probabilities.csv"))?);
    writeln!(
        f1,
        "total_ions,angle_deg,diffuse_count,trap_count,reflect_count,deviate_count,sputter_count,diffuse_pct,trap_pct,reflect_pct,deviate_pct,sputter_pct,diffuse_se_pct,trap_se_pct,reflect_se_pct,deviate_se_pct,sputter_se_pct,hardening_eff_pct,crn_compounds,fen_compounds,nin_compounds,interstitial_traps,sputtered_metal_atoms,sputtered_fe,sputtered_cr,sputtered_ni,sputtering_yield,mean_depth_a"
    )?;
    writeln!(
        f1,
        "{},{:.2},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{},{},{},{},{:.4},{:.3}",
        ens.total_ions,
        ens.angle_deg,
        ens.diffuse_count,
        ens.trap_count,
        ens.reflect_count,
        ens.deviate_count,
        ens.sputter_count,
        ens.diffuse_pct,
        ens.trap_pct,
        ens.reflect_pct,
        ens.deviate_pct,
        ens.sputter_pct,
        ens.diffuse_se_pct,
        ens.trap_se_pct,
        ens.reflect_se_pct,
        ens.deviate_se_pct,
        ens.sputter_se_pct,
        ens.hardening_efficiency_pct,
        ens.crn_compounds,
        ens.fen_compounds,
        ens.nin_compounds,
        ens.interstitial_traps,
        ens.total_sputtered_substrate_atoms,
        ens.sputtered_fe_atoms,
        ens.sputtered_cr_atoms,
        ens.sputtered_ni_atoms,
        ens.sputtering_yield,
        ens.mean_implanted_depth_a
    )?;

    let mut f2 = BufWriter::new(File::create(format!("{dir}/depth_profile.csv"))?);
    writeln!(f2, "layer_idx,depth_center_a,ion_count,ion_fraction_pct")?;
    let dz = ens.slab_thickness_a / DEPTH_BINS as f64;
    let total_imp: usize = ens.depth_hist.iter().sum();
    let denom = total_imp.max(1) as f64;
    for (b, &cnt) in ens.depth_hist.iter().enumerate() {
        let z_mid = (b as f64 + 0.5) * dz;
        writeln!(
            f2,
            "{},{:.3},{},{:.3}",
            b + 1,
            z_mid,
            cnt,
            100.0 * cnt as f64 / denom
        )?;
    }
    Ok(())
}

pub fn write_dose_csv(dir: &str, dose: &DoseReport) -> IoResult<()> {
    let mut f = BufWriter::new(File::create(format!("{dir}/dose_evolution.csv"))?);
    writeln!(
        f,
        "ion_index,fluence_1e15_cm2,retained_n_atoms,nitrogen_at_pct,crn_bonds,fen_bonds,nin_bonds,cumulative_sputtered_metal,sputter_yield,crystal_temp_k"
    )?;
    for p in &dose.points {
        writeln!(
            f,
            "{},{:.4},{},{:.3},{},{},{},{},{:.4},{:.2}",
            p.ion_index,
            p.fluence_1e15_cm2,
            p.retained_n_atoms,
            p.nitrogen_at_pct,
            p.crn_bonds,
            p.fen_bonds,
            p.nin_bonds,
            p.cumulative_sputtered_metal,
            p.sputter_yield,
            p.crystal_temp_k
        )?;
    }
    Ok(())
}

pub fn write_sweep_outputs(dir: &str, report: &SweepReport) -> IoResult<()> {
    let mut f = BufWriter::new(File::create(format!("{dir}/angle_sweep.csv"))?);
    writeln!(
        f,
        "angle_deg,total_ions,diffuse_pct,trap_pct,reflect_pct,deviate_pct,sputter_pct,hardening_efficiency_pct,model_predicted_pct,residual_pct,crn_compounds,fen_compounds,nin_compounds,sputtered_substrate_atoms,mean_implanted_depth_a,final_temp_k"
    )?;
    for s in &report.sweep_results {
        let pred = report.model_fit.predict(s.angle_deg);
        let resid = s.hardening_efficiency_pct - pred;
        writeln!(
            f,
            "{:.2},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:+.3},{},{},{},{},{:.3},{:.2}",
            s.angle_deg,
            s.total_ions,
            s.diffuse_pct,
            s.trap_pct,
            s.reflect_pct,
            s.deviate_pct,
            s.sputter_pct,
            s.hardening_efficiency_pct,
            pred,
            resid,
            s.crn_compounds,
            s.fen_compounds,
            s.nin_compounds,
            s.total_sputtered_substrate_atoms,
            s.mean_implanted_depth_a,
            s.final_temp_k
        )?;
    }

    let m = &report.model_fit;
    let mut jf = BufWriter::new(File::create(format!("{dir}/analytical_model.json"))?);
    writeln!(jf, "{{")?;
    writeln!(jf, "  \"p0_pct\": {:.4},", m.p0_pct)?;
    writeln!(jf, "  \"cos_power_p\": {:.4},", m.cos_power_p)?;
    writeln!(jf, "  \"channel_boost_c\": {:.4},", m.channel_boost_c)?;
    writeln!(jf, "  \"channel_angle_deg\": {:.3},", m.channel_angle_deg)?;
    writeln!(jf, "  \"channel_sigma_deg\": {:.3},", m.channel_sigma_deg)?;
    writeln!(jf, "  \"r_squared\": {:.5},", m.r_squared)?;
    writeln!(jf, "  \"rmse_pct\": {:.3},", m.rmse_pct)?;
    writeln!(jf, "  \"optimal_angle_deg\": {:.2},", m.optimal_angle_deg)?;
    writeln!(jf, "  \"max_hardening_pct\": {:.3},", m.max_hardening_pct)?;
    writeln!(jf, "  \"arrhenius_ea_ev\": {:.3},", m.arrhenius_ea_ev)?;
    writeln!(jf, "  \"arrhenius_d0_cm2_s\": {:.4e},", m.arrhenius_d0_cm2_s)?;
    writeln!(jf, "  \"arrhenius_d_at_temp_cm2_s\": {:.4e},", m.arrhenius_d_at_temp)?;
    writeln!(jf, "  \"formula\": \"{}\"", m.formula_text)?;
    writeln!(jf, "}}")?;
    Ok(())
}

pub fn write_summary(
    dir: &str,
    cfg: &Config,
    single: Option<&EnsembleSummary>,
    ens: Option<&EnsembleSummary>,
    sweep: Option<&SweepReport>,
    dose: Option<&DoseReport>,
    elapsed_s: f64,
) -> IoResult<()> {
    let mut f = BufWriter::new(File::create(format!("{dir}/summary.txt"))?);
    writeln!(f, "AISI 316L Plasma Nitriding Atomistic MD Studio v4.2 (Many-Body EAM-ZBL)")?;
    writeln!(f, "==========================================================================")?;
    writeln!(
        f,
        "Substrate Crystal:        {} atoms ({}x{}x{} FCC | 70% Fe, 18% Cr, 12% Ni)",
        cfg.atom_count(),
        cfg.cells_x,
        cfg.cells_y,
        cfg.cells_z
    )?;
    writeln!(
        f,
        "Plasma & Bias Setup:      N2 -> N+ ion | Bias = -{:.2} kV | Exact Height = {:.2} A above top atomic plane",
        cfg.voltage_kv, cfg.height_a
    )?;
    writeln!(
        f,
        "Vacuum Kinetics (N2):     P = {:.1e} bar | n_gas = {:.2e} m^-3 | MFP = {:.3} mm | Kn(5 A) = {:.2e} (collisionless)\nInteratomic Physics:      Many-Body Cleri-Rosato EAM-ZBL (Fe-Cr-Ni) + ZBL-Morse (Metal-N) + Oen-Robinson + Image-Charge + Debye-Coulomb",
        cfg.vacuum_bar, gas_number_density_m3(cfg.vacuum_bar, cfg.target_temp_k), nitrogen_mean_free_path_mm(cfg.vacuum_bar, cfg.target_temp_k), knudsen_number(cfg.vacuum_bar, cfg.target_temp_k, cfg.height_a)
    )?;
    writeln!(
        f,
        "Thermostat Regulation:    Target = {:.0} K (CSVR canonical bath, hard clamp @ {:.0} K)",
        cfg.target_temp_k, cfg.temp_clamp_k
    )?;
    writeln!(
        f,
        "Arrhenius Diffusivity:    D({:.0} K) = {:.3e} cm^2/s (D0 = 1.40e-2 cm^2/s, Ea = 1.15 eV)",
        cfg.target_temp_k,
        arrhenius_diffusivity_cm2_s(cfg.target_temp_k)
    )?;

    if let Some(s) = single {
        writeln!(f, "\n[Scenario 1: Single N+ Ion Impact (@ {:.1} deg)]", s.angle_deg)?;
        writeln!(
            f,
            "Outcome Counts:           Diffuse={} | Trap={} | Reflect={} | Deviate={} | Sputter={}",
            s.diffuse_count, s.trap_count, s.reflect_count, s.deviate_count, s.sputter_count
        )?;
        writeln!(
            f,
            "Implantation & Thermal:   Max Depth = {:.2} A | Final Temp = {:.1} K",
            s.mean_implanted_depth_a, s.final_temp_k
        )?;
    }

    if let Some(e) = ens {
        writeln!(
            f,
            "\n[Scenario 2: {}-Ion Parallel Statistical Ensemble (@ {:.1} deg, azim={:.1} deg, -{:.1} kV, bunch={})]",
            e.total_ions, e.angle_deg, e.azimuth_deg, e.voltage_kv, cfg.bunch_size
        )?;
        writeln!(
            f,
            "Reaction Counts (N={}): Diffuse={} | Trap={} | Reflect={} | Deviate={} | Sputter={}",
            e.total_ions, e.diffuse_count, e.trap_count, e.reflect_count, e.deviate_count, e.sputter_count
        )?;
        writeln!(
            f,
            "Probabilities (+/- SE):   Diffuse = {:.2} +/- {:.2}% | Trap = {:.2} +/- {:.2}% | Reflect = {:.2} +/- {:.2}% | Deviate = {:.2} +/- {:.2}% | Sputter = {:.2} +/- {:.2}%",
            e.diffuse_pct, e.diffuse_se_pct, e.trap_pct, e.trap_se_pct, e.reflect_pct, e.reflect_se_pct, e.deviate_pct, e.deviate_se_pct, e.sputter_pct, e.sputter_se_pct
        )?;
        writeln!(
            f,
            "Hardening Efficiency:     {:.2}% (Diffuse + Trap) | Mean Depth = {:.2} A | Final Temp = {:.1} K",
            e.hardening_efficiency_pct, e.mean_implanted_depth_a, e.final_temp_k
        )?;
        writeln!(
            f,
            "Chemical Nitride Bonds:   CrN = {} | FeN = {} | NiN = {} | Interstitial = {}",
            e.crn_compounds,
            e.fen_compounds,
            e.nin_compounds,
            e.interstitial_traps
        )?;
        writeln!(
            f,
            "Sputtered Metal Audit:    Total = {} (Fe={}, Cr={}, Ni={}) | Sputtering Yield Y = {:.4} atoms/ion",
            e.total_sputtered_substrate_atoms,
            e.sputtered_fe_atoms,
            e.sputtered_cr_atoms,
            e.sputtered_ni_atoms,
            e.sputtering_yield
        )?;
    }

    if let Some(sw) = sweep {
        writeln!(f, "\n[Scenario 3: Incident Angle Optimization Sweep (0..90 deg)]")?;
        writeln!(
            f,
            "Optimal Incident Angle:   {:.2} deg (Hardening Efficiency = {:.2}%)",
            sw.model_fit.optimal_angle_deg, sw.model_fit.max_hardening_pct
        )?;
        writeln!(
            f,
            "Analytical Formula:       {}",
            sw.model_fit.formula_text
        )?;
    }

    if let Some(d) = dose {
        writeln!(
            f,
            "\n[Scenario 4: Sequential Cumulative-Dose Fluence Evolution ({} ions @ {:.1} deg, -{:.1} kV)]",
            d.total_sequential_ions, d.angle_deg, d.voltage_kv
        )?;
        writeln!(
            f,
            "Final Fluence & Uptake:   {:.2} x 10^15 ions/cm^2 -> {} retained N atoms ({:.2} at.% N)",
            d.final_fluence_1e15_cm2, d.final_retained_n, d.final_nitrogen_at_pct
        )?;
        writeln!(
            f,
            "Surface Chemistry/Erosion:CrN Bonds = {} | Cumulative Sputtered Metal Atoms = {}",
            d.final_crn_bonds, d.final_sputtered_metal
        )?;
    }

    writeln!(f, "\nWall-clock runtime:       {:.2} s", elapsed_s)
}
