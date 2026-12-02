//! High-precision 1440-atom (`6x6x10` FCC AISI 316L) physical validation study:
//! - Monolithic mode (`validate`): executes all 8 cases locally.
//! - Distributed 8-Runner Map-Reduce mode (`validate-case --case-id 0..7` -> `merge-validate`):
//!   executes all 8 cases simultaneously on 8 dedicated GitHub-hosted Runners with exact parity.
//! Strictly locked to the 1440-atom production crystal (no 720-atom or 2880-atom runs).

use crate::config::Config;
use crate::physics::PairTable;
use crate::solver::{EquilibratedSnapshot, equilibrate_substrate, run_ensemble};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

type Res<T = ()> = Result<T, Box<dyn std::error::Error>>;

pub const VALIDATION_CASE_COUNT: usize = 8;

#[derive(Clone, Debug)]
struct ValidationRow {
    case_id: usize,
    section: String,
    case_name: String,
    atoms: usize,
    voltage_kv: f64,
    angle_deg: f64,
    azimuth_deg: f64,
    temp_k: f64,
    seed: u64,
    total_ions: usize,
    diffuse_pct: f64,
    diffuse_se_pct: f64,
    trap_pct: f64,
    trap_se_pct: f64,
    reflect_pct: f64,
    reflect_se_pct: f64,
    deviate_pct: f64,
    deviate_se_pct: f64,
    sputter_pct: f64,
    sputter_se_pct: f64,
    hardening_eff_pct: f64,
    crn_compounds: usize,
    fen_compounds: usize,
    nin_compounds: usize,
    sputtering_yield: f64,
    mean_depth_a: f64,
}

#[derive(Clone, Debug)]
struct CaseSpec {
    case_id: usize,
    section: &'static str,
    case_name: &'static str,
    voltage_kv: f64,
    azimuth_deg: f64,
    temp_k: f64,
    seed: u64,
}

fn build_case_specs(base_cfg: &Config) -> Vec<CaseSpec> {
    vec![
        CaseSpec {
            case_id: 0,
            section: "voltage",
            case_name: "low_energy_2kV",
            voltage_kv: 2.0,
            azimuth_deg: base_cfg.azimuth_deg,
            temp_k: base_cfg.target_temp_k,
            seed: base_cfg.seed,
        },
        CaseSpec {
            case_id: 1,
            section: "voltage",
            case_name: "mid_energy_5kV",
            voltage_kv: 5.0,
            azimuth_deg: base_cfg.azimuth_deg,
            temp_k: base_cfg.target_temp_k,
            seed: base_cfg.seed,
        },
        CaseSpec {
            case_id: 2,
            section: "voltage",
            case_name: "nominal_10kV",
            voltage_kv: 10.0,
            azimuth_deg: base_cfg.azimuth_deg,
            temp_k: base_cfg.target_temp_k,
            seed: base_cfg.seed,
        },
        CaseSpec {
            case_id: 3,
            section: "voltage",
            case_name: "high_energy_15kV",
            voltage_kv: 15.0,
            azimuth_deg: base_cfg.azimuth_deg,
            temp_k: base_cfg.target_temp_k,
            seed: base_cfg.seed,
        },
        CaseSpec {
            case_id: 4,
            section: "sensitivity",
            case_name: "seed_A_300K_azim0",
            voltage_kv: base_cfg.voltage_kv,
            azimuth_deg: 0.0,
            temp_k: base_cfg.target_temp_k,
            seed: base_cfg.seed,
        },
        CaseSpec {
            case_id: 5,
            section: "sensitivity",
            case_name: "seed_B_300K_azim0",
            voltage_kv: base_cfg.voltage_kv,
            azimuth_deg: 0.0,
            temp_k: base_cfg.target_temp_k,
            seed: base_cfg.seed.wrapping_add(99_991),
        },
        CaseSpec {
            case_id: 6,
            section: "sensitivity",
            case_name: "plane_111_300K_azim45",
            voltage_kv: base_cfg.voltage_kv,
            azimuth_deg: 45.0,
            temp_k: base_cfg.target_temp_k,
            seed: base_cfg.seed,
        },
        CaseSpec {
            case_id: 7,
            section: "sensitivity",
            case_name: "elevated_450K_azim0",
            voltage_kv: base_cfg.voltage_kv,
            azimuth_deg: 0.0,
            temp_k: 450.0,
            seed: base_cfg.seed,
        },
    ]
}

fn eval_case(
    base_cfg: &Config,
    pairs: &PairTable,
    spec: &CaseSpec,
    shared_nom: Option<&EquilibratedSnapshot>,
) -> ValidationRow {
    let mut c = base_cfg.clone();
    c.cells_x = 6;
    c.cells_y = 6;
    c.cells_z = 10;
    c.target_temp_k = spec.temp_k;
    c.temp_clamp_k = (spec.temp_k + 200.0).max(500.0);
    c.seed = spec.seed;
    let val_ions = c.validate_ions.max(100);

    let snap = if let Some(s) = shared_nom
        && (spec.temp_k - base_cfg.target_temp_k).abs() < 1e-6
        && spec.seed == base_cfg.seed
    {
        s.clone()
    } else {
        equilibrate_substrate(&c, pairs)
    };

    let s = run_ensemble(
        &c,
        &snap,
        pairs,
        c.angle_deg,
        spec.azimuth_deg,
        spec.voltage_kv,
        val_ions,
        None,
    );
    println!(
        "  [Case {:02} | {:<11}] {:<21} | {:>4.1} kV | {:>3.0} K | az={:>4.1} | Diff={:>5.2}% | Trap={:>5.2}% | Sput={:>5.2}% | Eff={:>5.2}%",
        spec.case_id,
        spec.section,
        spec.case_name,
        spec.voltage_kv,
        spec.temp_k,
        spec.azimuth_deg,
        s.diffuse_pct,
        s.trap_pct,
        s.sputter_pct,
        s.hardening_efficiency_pct
    );

    ValidationRow {
        case_id: spec.case_id,
        section: spec.section.to_string(),
        case_name: spec.case_name.to_string(),
        atoms: s.substrate_atoms,
        voltage_kv: spec.voltage_kv,
        angle_deg: c.angle_deg,
        azimuth_deg: spec.azimuth_deg,
        temp_k: spec.temp_k,
        seed: spec.seed,
        total_ions: s.total_ions,
        diffuse_pct: s.diffuse_pct,
        diffuse_se_pct: s.diffuse_se_pct,
        trap_pct: s.trap_pct,
        trap_se_pct: s.trap_se_pct,
        reflect_pct: s.reflect_pct,
        reflect_se_pct: s.reflect_se_pct,
        deviate_pct: s.deviate_pct,
        deviate_se_pct: s.deviate_se_pct,
        sputter_pct: s.sputter_pct,
        sputter_se_pct: s.sputter_se_pct,
        hardening_eff_pct: s.hardening_efficiency_pct,
        crn_compounds: s.crn_compounds,
        fen_compounds: s.fen_compounds,
        nin_compounds: s.nin_compounds,
        sputtering_yield: s.sputtering_yield,
        mean_depth_a: s.mean_implanted_depth_a,
    }
}

fn write_row_csv(w: &mut BufWriter<File>, r: &ValidationRow) -> Res {
    writeln!(
        w,
        "{},{},{},{},{:.2},{:.2},{:.2},{:.1},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{:.4},{:.3}",
        r.case_id,
        r.section,
        r.case_name,
        r.atoms,
        r.voltage_kv,
        r.angle_deg,
        r.azimuth_deg,
        r.temp_k,
        r.seed,
        r.total_ions,
        r.diffuse_pct,
        r.diffuse_se_pct,
        r.trap_pct,
        r.trap_se_pct,
        r.reflect_pct,
        r.reflect_se_pct,
        r.deviate_pct,
        r.deviate_se_pct,
        r.sputter_pct,
        r.sputter_se_pct,
        r.hardening_eff_pct,
        r.crn_compounds,
        r.fen_compounds,
        r.nin_compounds,
        r.sputtering_yield,
        r.mean_depth_a
    )?;
    Ok(())
}

const VAL_CSV_HEADER: &str = "case_id,section,case,atoms,voltage_kv,angle_deg,azimuth_deg,temp_k,seed,total_ions,diffuse_pct,diffuse_se_pct,trap_pct,trap_se_pct,reflect_pct,reflect_se_pct,deviate_pct,deviate_se_pct,sputter_pct,sputter_se_pct,hardening_eff_pct,crn_compounds,fen_compounds,nin_compounds,sputtering_yield,mean_depth_a";

fn write_validation_outputs(out_dir: &str, rows: &[ValidationRow]) -> Res {
    std::fs::create_dir_all(out_dir)?;
    let mut csv = BufWriter::new(File::create(format!("{out_dir}/validation.csv"))?);
    writeln!(csv, "{VAL_CSV_HEADER}")?;
    for r in rows {
        write_row_csv(&mut csv, r)?;
    }

    let ref_row = rows.first().ok_or("no validation rows to write")?;
    let mut md = BufWriter::new(File::create(format!("{out_dir}/validation.md"))?);
    writeln!(
        md,
        "# AISI 316L Plasma Nitriding — 1440-Atom High-Precision Validation Report\n"
    )?;
    writeln!(
        md,
        "- **Crystal:** Strictly `1440` atoms (`6x6x10` FCC, 70% Fe / 18% Cr / 12% Ni, Many-Body EAM-ZBL + Oen-Robinson + Image-Charge)"
    )?;
    writeln!(
        md,
        "- **Reference Angle:** `{:.1} deg` | **Statistics:** `{}` N+ ions per case (binomial SE reported)\n",
        ref_row.angle_deg, ref_row.total_ions
    )?;

    writeln!(
        md,
        "## 1. Bias Voltage Sensitivity (1440-Atom Crystal @ {:.0} K, {:.1} deg)\n",
        ref_row.temp_k, ref_row.angle_deg
    )?;
    writeln!(
        md,
        "| Case | Bias (kV) | Diffuse (%) | Trap (%) | Reflect (%) | Deviate (%) | Sputter (%) | Hardening Eff (%) | CrN Bonds | Sputter Yield Y | Mean Depth (A) |"
    )?;
    writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")?;
    for r in rows.iter().filter(|r| r.section == "voltage") {
        writeln!(
            md,
            "| {} | -{:.1} | {:.2} +/- {:.2} | {:.2} +/- {:.2} | {:.2} +/- {:.2} | {:.2} +/- {:.2} | {:.2} +/- {:.2} | **{:.2}** | {} | {:.4} | {:.2} |",
            r.case_name,
            r.voltage_kv,
            r.diffuse_pct,
            r.diffuse_se_pct,
            r.trap_pct,
            r.trap_se_pct,
            r.reflect_pct,
            r.reflect_se_pct,
            r.deviate_pct,
            r.deviate_se_pct,
            r.sputter_pct,
            r.sputter_se_pct,
            r.hardening_eff_pct,
            r.crn_compounds,
            r.sputtering_yield,
            r.mean_depth_a
        )?;
    }

    let nom_v = rows
        .iter()
        .find(|r| r.section == "sensitivity")
        .map_or(10.0, |r| r.voltage_kv);
    writeln!(
        md,
        "\n## 2. Reproducibility, Azimuthal Plane & Thermal Sensitivity (1440-Atom Crystal @ -{:.1} kV)\n",
        nom_v
    )?;
    writeln!(
        md,
        "| Case | Temp (K) | Azimuth (deg) | Diffuse (%) | Trap (%) | Reflect (%) | Deviate (%) | Sputter (%) | Hardening Eff (%) | CrN Bonds | Mean Depth (A) |"
    )?;
    writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")?;
    for r in rows.iter().filter(|r| r.section == "sensitivity") {
        writeln!(
            md,
            "| {} | {:.0} | {:.1} | {:.2} +/- {:.2} | {:.2} +/- {:.2} | {:.2} +/- {:.2} | {:.2} +/- {:.2} | {:.2} +/- {:.2} | **{:.2}** | {} | {:.2} |",
            r.case_name,
            r.temp_k,
            r.azimuth_deg,
            r.diffuse_pct,
            r.diffuse_se_pct,
            r.trap_pct,
            r.trap_se_pct,
            r.reflect_pct,
            r.reflect_se_pct,
            r.deviate_pct,
            r.deviate_se_pct,
            r.sputter_pct,
            r.sputter_se_pct,
            r.hardening_eff_pct,
            r.crn_compounds,
            r.mean_depth_a
        )?;
    }

    if let (Some(a), Some(b)) = (
        rows.iter().find(|r| r.case_id == 4),
        rows.iter().find(|r| r.case_id == 5),
    ) {
        let diff = (a.hardening_eff_pct - b.hardening_eff_pct).abs();
        writeln!(
            md,
            "\n- **Independent-Seed Reproducibility Check (1440 atoms, {} ions):** `|Eff(Seed A) - Eff(Seed B)| = {:.2}%`\n",
            a.total_ions, diff
        )?;
    }
    Ok(())
}

/// Monolithic 8-case 1440-atom validation (`validate`).
pub fn run_validation(base_cfg: &Config) -> Res {
    std::fs::create_dir_all(&base_cfg.out)?;
    let pairs = PairTable::new();
    let mut prod_cfg = base_cfg.clone();
    prod_cfg.cells_x = 6;
    prod_cfg.cells_y = 6;
    prod_cfg.cells_z = 10;

    println!(
        "=== Running 1440-Atom High-Precision Physical Validation ({} N+ ions/case) ===",
        prod_cfg.validate_ions.max(100)
    );
    let snap_nom = equilibrate_substrate(&prod_cfg, &pairs);
    let specs = build_case_specs(&prod_cfg);
    let rows: Vec<ValidationRow> = specs
        .iter()
        .map(|sp| eval_case(&prod_cfg, &pairs, sp, Some(&snap_nom)))
        .collect();
    write_validation_outputs(&prod_cfg.out, &rows)?;
    println!("1440-atom validation complete -> {}/validation.md & validation.csv", prod_cfg.out);
    Ok(())
}

/// Distributed parallel runner worker (`validate-case --case-id 0..7 --out DIR`).
pub fn run_validation_case(base_cfg: &Config) -> Res {
    std::fs::create_dir_all(&base_cfg.out)?;
    let specs = build_case_specs(base_cfg);
    let spec = specs.get(base_cfg.case_id).ok_or_else(|| {
        format!(
            "invalid --case-id {} for validate-case (expected 0..{})",
            base_cfg.case_id,
            specs.len()
        )
    })?;
    let pairs = PairTable::new();
    let row = eval_case(base_cfg, &pairs, spec, None);
    let path = format!("{}/val_case_{:02}.csv", base_cfg.out, spec.case_id);
    let mut f = BufWriter::new(File::create(&path)?);
    writeln!(f, "{VAL_CSV_HEADER}")?;
    write_row_csv(&mut f, &row)?;
    println!("Validation case {:02} written -> {path}", spec.case_id);
    Ok(())
}

fn collect_val_csvs(dir: &Path, out: &mut Vec<PathBuf>) -> Res {
    if !dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_dir() {
            collect_val_csvs(&p, out)?;
        } else if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && name.starts_with("val_case_")
            && name.ends_with(".csv")
        {
            out.push(p);
        }
    }
    Ok(())
}

/// Merges all `val_case_*.csv` outputs from parallel runners into unified `validation.{csv,md}`.
pub fn merge_validation(cfg: &Config) -> Res {
    let mut files = Vec::new();
    collect_val_csvs(Path::new(&cfg.in_dir), &mut files)?;
    files.sort();
    if files.is_empty() {
        return Err(format!("no val_case_*.csv found under '{}'", cfg.in_dir).into());
    }
    let mut by_id: BTreeMap<usize, ValidationRow> = BTreeMap::new();
    for fpath in &files {
        let txt = std::fs::read_to_string(fpath)?;
        for line in txt.lines().skip(1) {
            if line.trim().is_empty() {
                continue;
            }
            let c: Vec<&str> = line.split(',').map(str::trim).collect();
            if c.len() < 26 {
                continue;
            }
            let r = ValidationRow {
                case_id: c[0].parse()?,
                section: c[1].to_string(),
                case_name: c[2].to_string(),
                atoms: c[3].parse()?,
                voltage_kv: c[4].parse()?,
                angle_deg: c[5].parse()?,
                azimuth_deg: c[6].parse()?,
                temp_k: c[7].parse()?,
                seed: c[8].parse()?,
                total_ions: c[9].parse()?,
                diffuse_pct: c[10].parse()?,
                diffuse_se_pct: c[11].parse()?,
                trap_pct: c[12].parse()?,
                trap_se_pct: c[13].parse()?,
                reflect_pct: c[14].parse()?,
                reflect_se_pct: c[15].parse()?,
                deviate_pct: c[16].parse()?,
                deviate_se_pct: c[17].parse()?,
                sputter_pct: c[18].parse()?,
                sputter_se_pct: c[19].parse()?,
                hardening_eff_pct: c[20].parse()?,
                crn_compounds: c[21].parse()?,
                fen_compounds: c[22].parse()?,
                nin_compounds: c[23].parse()?,
                sputtering_yield: c[24].parse()?,
                mean_depth_a: c[25].parse()?,
            };
            by_id.insert(r.case_id, r);
        }
    }
    let rows: Vec<ValidationRow> = by_id.into_values().collect();
    write_validation_outputs(&cfg.out, &rows)?;
    println!(
        "Merged {} parallel validation cases -> {}/validation.md & validation.csv",
        rows.len(),
        cfg.out
    );
    Ok(())
}
