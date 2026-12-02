//! Incident angle optimization sweep (0..90 deg + FCC [001], [101], [111] channels),
//! nonlinear least-squares analytical angular-channeling formula fit, and Arrhenius law.

use crate::classifier::EnsembleSummary;
use crate::config::Config;
use crate::physics::{PairTable, arrhenius_diffusivity_cm2_s};
use crate::solver::{EquilibratedSnapshot, run_ensemble};

pub const SWEEP_ANGLES_DEG: [f64; 21] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
    11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0,
];

#[derive(Clone, Debug)]
pub struct AnalyticalModelFit {
    pub p0_pct: f64,
    pub cos_power_p: f64,
    pub channel_boost_c: f64,
    pub channel_angle_deg: f64,
    pub channel_sigma_deg: f64,
    pub r_squared: f64,
    pub rmse_pct: f64,
    pub optimal_angle_deg: f64,
    pub max_hardening_pct: f64,
    pub arrhenius_ea_ev: f64,
    pub arrhenius_d0_cm2_s: f64,
    pub arrhenius_d_at_temp: f64,
    pub formula_text: String,
}

impl AnalyticalModelFit {
    pub fn predict(&self, theta_deg: f64) -> f64 {
        let cos_t = theta_deg.to_radians().cos().max(0.0);
        let base = self.p0_pct * cos_t.powf(self.cos_power_p);
        let diff = theta_deg - self.channel_angle_deg;
        let gauss =
            self.channel_boost_c * (-(diff * diff) / (2.0 * self.channel_sigma_deg.powi(2))).exp();
        (base + gauss).clamp(0.0, 100.0)
    }
}

#[derive(Clone, Debug)]
pub struct SweepReport {
    pub sweep_results: Vec<EnsembleSummary>,
    pub model_fit: AnalyticalModelFit,
}

pub fn run_angle_sweep(
    cfg: &Config,
    snap: &EquilibratedSnapshot,
    pairs: &PairTable,
) -> SweepReport {
    let mut sweep_results = Vec::with_capacity(SWEEP_ANGLES_DEG.len());
    for &angle in &SWEEP_ANGLES_DEG {
        let summary = run_ensemble(
            cfg,
            snap,
            pairs,
            angle,
            cfg.azimuth_deg,
            cfg.voltage_kv,
            cfg.sweep_ions_per_angle,
            None,
        );
        println!(
            "  angle {:>5.2} deg | Diff {:>5.1}% | Trap {:>5.1}% (CrN:{:>4}) | Refl {:>5.1}% | Dev {:>5.1}% | Sput {:>5.1}% | Eff {:>5.1}%",
            angle,
            summary.diffuse_pct,
            summary.trap_pct,
            summary.crn_compounds,
            summary.reflect_pct,
            summary.deviate_pct,
            summary.sputter_pct,
            summary.hardening_efficiency_pct
        );
        sweep_results.push(summary);
    }

    let model_fit = fit_angular_channeling_model(&sweep_results, cfg.target_temp_k);
    SweepReport {
        sweep_results,
        model_fit,
    }
}

pub fn fit_angular_channeling_model(data: &[EnsembleSummary], temp_k: f64) -> AnalyticalModelFit {
    if data.is_empty() {
        return AnalyticalModelFit {
            p0_pct: 0.0,
            cos_power_p: 1.0,
            channel_boost_c: 0.0,
            channel_angle_deg: 0.0,
            channel_sigma_deg: 10.0,
            r_squared: 0.0,
            rmse_pct: 0.0,
            optimal_angle_deg: 0.0,
            max_hardening_pct: 0.0,
            arrhenius_ea_ev: 1.15,
            arrhenius_d0_cm2_s: 1.4e-2,
            arrhenius_d_at_temp: arrhenius_diffusivity_cm2_s(temp_k),
            formula_text: "N/A".into(),
        };
    }
    let xs: Vec<f64> = data.iter().map(|d| d.angle_deg).collect();
    let ys: Vec<f64> = data.iter().map(|d| d.hardening_efficiency_pct).collect();

    let mut opt_idx = 0usize;
    for i in 1..data.len() {
        let a = &data[i];
        let b = &data[opt_idx];
        let better = (a.hardening_efficiency_pct > b.hardening_efficiency_pct + 1e-6)
            || ((a.hardening_efficiency_pct - b.hardening_efficiency_pct).abs() <= 1e-6
                && a.sputter_pct < b.sputter_pct - 1e-6)
            || ((a.hardening_efficiency_pct - b.hardening_efficiency_pct).abs() <= 1e-6
                && (a.sputter_pct - b.sputter_pct).abs() <= 1e-6
                && a.reflect_pct < b.reflect_pct - 1e-6)
            || ((a.hardening_efficiency_pct - b.hardening_efficiency_pct).abs() <= 1e-6
                && (a.sputter_pct - b.sputter_pct).abs() <= 1e-6
                && (a.reflect_pct - b.reflect_pct).abs() <= 1e-6
                && a.mean_implanted_depth_a > b.mean_implanted_depth_a);
        if better {
            opt_idx = i;
        }
    }
    let optimal_angle_deg = xs[opt_idx];
    let max_hardening_pct = ys[opt_idx];

    let eval_sse = |p: &[f64; 5]| -> f64 {
        let mut sse = 0.0;
        for (&theta, &y_obs) in xs.iter().zip(ys.iter()) {
            let cos_t = theta.to_radians().cos().max(0.0);
            let y_hat = (p[0] * cos_t.powf(p[1])
                + p[2] * (-((theta - p[3]).powi(2)) / (2.0 * p[4] * p[4])).exp())
            .clamp(0.0, 100.0);
            let err = y_obs - y_hat;
            sse += err * err;
        }
        sse
    };

    let mut best_params = [ys[0].max(10.0), 1.4, 5.0, optimal_angle_deg, 12.0];
    let mut best_sse = f64::MAX;

    for p0_step in 2..=10 {
        let p0 = p0_step as f64 * 10.0;
        for pow_step in 1..=12 {
            let p_exp = 0.25 * pow_step as f64;
            for c_step in 0..=6 {
                let c_boost = c_step as f64 * 4.0;
                for &tc in &[0.0, optimal_angle_deg, 5.0, 10.0, 15.0, 45.0] {
                    let cand = [p0, p_exp, c_boost, tc, 12.0];
                    let sse = eval_sse(&cand);
                    if sse < best_sse {
                        best_sse = sse;
                        best_params = cand;
                    }
                }
            }
        }
    }

    let mut steps = [5.0, 0.25, 2.5, 2.5, 2.0];
    let mins = [1.0, 0.08, 0.0, 0.0, 4.0];
    let maxs = [100.0, 6.0, 50.0, 80.0, 35.0];
    for _ in 0..140 {
        for dim in 0..5 {
            for &dir in &[-1.0, 1.0] {
                let mut cand = best_params;
                cand[dim] = (cand[dim] + dir * steps[dim]).clamp(mins[dim], maxs[dim]);
                let sse = eval_sse(&cand);
                if sse < best_sse {
                    best_sse = sse;
                    best_params = cand;
                }
            }
        }
        for s in &mut steps {
            *s *= 0.92;
        }
    }

    let n = ys.len().max(1) as f64;
    let y_mean = ys.iter().sum::<f64>() / n;
    let sst: f64 = ys.iter().map(|&y| (y - y_mean).powi(2)).sum();
    let r_squared = if sst > 1e-9 {
        (1.0 - best_sse / sst).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let rmse_pct = (best_sse / n).sqrt();
    let ea_ev = 1.15;
    let d0_cm2_s = 1.4e-2;
    let d_at_temp = arrhenius_diffusivity_cm2_s(temp_k);

    let formula_text = format!(
        "P_ret(theta) = {:.2} * cos(theta)^{:.3} + {:.2} * exp(-(theta - {:.2})^2 / (2 * {:.2}^2))  [R^2 = {:.4}, RMSE = {:.2}%]",
        best_params[0],
        best_params[1],
        best_params[2],
        best_params[3],
        best_params[4],
        r_squared,
        rmse_pct
    );

    AnalyticalModelFit {
        p0_pct: best_params[0],
        cos_power_p: best_params[1],
        channel_boost_c: best_params[2],
        channel_angle_deg: best_params[3],
        channel_sigma_deg: best_params[4],
        r_squared,
        rmse_pct,
        optimal_angle_deg,
        max_hardening_pct,
        arrhenius_ea_ev: ea_ev,
        arrhenius_d0_cm2_s: d0_cm2_s,
        arrhenius_d_at_temp: d_at_temp,
        formula_text,
    }
}

/// Distributed parallel runner worker (`sweep-angle --angle-deg A --sweep-ions N --out DIR`):
/// runs ONE incident angle on a dedicated GitHub-hosted Runner and writes `sweep_angle.csv`.
pub fn run_single_sweep_angle(cfg: &Config) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(&cfg.out)?;
    let pairs = PairTable::new();
    let mut c = cfg.clone();
    c.cells_x = 6;
    c.cells_y = 6;
    c.cells_z = 10;
    let snap = crate::solver::equilibrate_substrate(&c, &pairs);
    let s = run_ensemble(
        &c,
        &snap,
        &pairs,
        c.angle_deg,
        c.azimuth_deg,
        c.voltage_kv,
        c.sweep_ions_per_angle,
        None,
    );
    println!(
        "  [Parallel Sweep Runner] angle {:>5.2} deg ({} ions) | Diff {:>5.1}% | Trap {:>5.1}% (CrN:{:>4}) | Refl {:>5.1}% | Dev {:>5.1}% | Sput {:>5.1}% | Eff {:>5.1}%",
        s.angle_deg,
        s.total_ions,
        s.diffuse_pct,
        s.trap_pct,
        s.crn_compounds,
        s.reflect_pct,
        s.deviate_pct,
        s.sputter_pct,
        s.hardening_efficiency_pct
    );
    let path = format!("{}/sweep_angle.csv", c.out);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    use std::io::Write;
    writeln!(
        f,
        "angle_deg,azimuth_deg,voltage_kv,substrate_atoms,slab_thickness_a,total_ions,diffuse_pct,trap_pct,reflect_pct,deviate_pct,sputter_pct,hardening_efficiency_pct,crn_compounds,fen_compounds,nin_compounds,sputtered_substrate_atoms,mean_implanted_depth_a,final_temp_k"
    )?;
    writeln!(
        f,
        "{:.3},{:.3},{:.3},{},{:.4},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{},{},{:.4},{:.2}",
        s.angle_deg,
        s.azimuth_deg,
        s.voltage_kv,
        s.substrate_atoms,
        s.slab_thickness_a,
        s.total_ions,
        s.diffuse_pct,
        s.trap_pct,
        s.reflect_pct,
        s.deviate_pct,
        s.sputter_pct,
        s.hardening_efficiency_pct,
        s.crn_compounds,
        s.fen_compounds,
        s.nin_compounds,
        s.total_sputtered_substrate_atoms,
        s.mean_implanted_depth_a,
        s.final_temp_k
    )?;
    Ok(())
}

fn collect_sweep_csvs(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) -> Result<(), Box<dyn std::error::Error>> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_dir() {
            collect_sweep_csvs(&p, out)?;
        } else if p.file_name().and_then(|s| s.to_str()) == Some("sweep_angle.csv") {
            out.push(p);
        }
    }
    Ok(())
}

/// Merges all `sweep_angle.csv` files from parallel sweep runners, fits the analytical
/// angular-channeling formula, and writes `angle_sweep.csv` + `analytical_model.json`.
pub fn merge_sweep_angles(cfg: &Config) -> Result<SweepReport, Box<dyn std::error::Error>> {
    std::fs::create_dir_all(&cfg.out)?;
    let mut files = Vec::new();
    collect_sweep_csvs(std::path::Path::new(&cfg.in_dir), &mut files)?;
    files.sort();
    if files.is_empty() {
        return Err(format!("no sweep_angle.csv files found under '{}'", cfg.in_dir).into());
    }
    let mut by_angle_centideg: std::collections::BTreeMap<i64, EnsembleSummary> =
        std::collections::BTreeMap::new();
    for fpath in &files {
        let txt = std::fs::read_to_string(fpath)?;
        for line in txt.lines().skip(1) {
            if line.trim().is_empty() {
                continue;
            }
            let c: Vec<&str> = line.split(',').map(str::trim).collect();
            if c.len() < 18 {
                continue;
            }
            let rec = EnsembleSummary {
                angle_deg: c[0].parse()?,
                azimuth_deg: c[1].parse()?,
                voltage_kv: c[2].parse()?,
                substrate_atoms: c[3].parse()?,
                slab_thickness_a: c[4].parse()?,
                total_ions: c[5].parse()?,
                diffuse_pct: c[6].parse()?,
                trap_pct: c[7].parse()?,
                reflect_pct: c[8].parse()?,
                deviate_pct: c[9].parse()?,
                sputter_pct: c[10].parse()?,
                hardening_efficiency_pct: c[11].parse()?,
                crn_compounds: c[12].parse()?,
                fen_compounds: c[13].parse()?,
                nin_compounds: c[14].parse()?,
                total_sputtered_substrate_atoms: c[15].parse()?,
                mean_implanted_depth_a: c[16].parse()?,
                final_temp_k: c[17].parse()?,
                ..EnsembleSummary::default()
            };
            let key = (rec.angle_deg * 100.0).round() as i64;
            by_angle_centideg.insert(key, rec);
        }
    }
    let sweep_results: Vec<EnsembleSummary> = by_angle_centideg.into_values().collect();
    let model_fit = fit_angular_channeling_model(&sweep_results, cfg.target_temp_k);
    let report = SweepReport {
        sweep_results,
        model_fit,
    };
    crate::output::write_sweep_outputs(&cfg.out, &report)?;
    println!(
        "Merged {} parallel sweep angles -> Optimal: {:.2} deg ({:.2}%) | {}",
        report.sweep_results.len(),
        report.model_fit.optimal_angle_deg,
        report.model_fit.max_hardening_pct,
        report.model_fit.formula_text
    );
    Ok(report)
}
