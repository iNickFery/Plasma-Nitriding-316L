//! High-accuracy v2.0 1440-Atom MD Simulator (Many-Body EAM-ZBL + Local Oen-Robinson Stopping
//! + Sequential Cumulative-Dose Fluence + Closed-Loop RBF 8D L-SHADE + 3D WebGL2 Studio).

mod analysis;
mod check;
mod cinema;
mod classifier;
mod config;
mod lattice;
mod movie;
mod optimize;
mod output;
mod physics;
mod plot;
mod solver;
mod trials;
mod validate;

use config::Config;
use physics::PairTable;
use std::time::Instant;

fn run_full_pipeline(cfg: &Config) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    std::fs::create_dir_all(&cfg.out)?;
    let pairs = PairTable::new();

    println!("============================================================================");
    println!("  AISI 316L Plasma Nitriding MD Studio v4.0 (Many-Body EAM-ZBL | Rust 1.100)");
    println!("============================================================================");
    println!(
        "  Crystal   : {} atoms ({}x{}x{} FCC | 70% Fe, 18% Cr, 12% Ni)",
        cfg.atom_count(),
        cfg.cells_x,
        cfg.cells_y,
        cfg.cells_z
    );
    println!(
        "  Physics   : Many-Body Cleri-Rosato EAM-ZBL + Oen-Robinson Stopping + Debye-Coulomb"
    );
    println!(
        "  Plasma    : N+ ion | Bias: -{:.1} kV | Height: {:.1} A | Vacuum: {:.1e} bar",
        cfg.voltage_kv, cfg.height_a, cfg.vacuum_bar
    );
    println!(
        "  Thermostat: {:.0} K target (Berendsen rear bath, hard clamp @ {:.0} K)",
        cfg.target_temp_k, cfg.temp_clamp_k
    );
    println!("----------------------------------------------------------------------------");

    println!(
        "\n[0/5] Equilibrating {}-atom 316L crystal at {:.0} K under Many-Body EAM...",
        cfg.atom_count(),
        cfg.target_temp_k
    );
    let snap = solver::equilibrate_substrate(cfg, &pairs);
    println!("  Shared EquilibratedSnapshot ready (T_eq = {:.1} K)", snap.equil_temp_k);

    println!("\n[1/5] Running Single N+ Ion Impact (@ {:.1} deg)...", cfg.angle_deg);
    let (single, movie_opt) = solver::run_single_ion(cfg, &snap, &pairs, cfg.angle_deg, cfg.movie);
    output::write_timeseries_csv(&format!("{}/single_ion_timeseries.csv", cfg.out), &single)?;
    if let Some(ref m) = movie_opt {
        movie::save_movie_bin(m, &format!("{}/movie.bin", cfg.out))?;
        movie::render_all(&cfg.out)?;
        movie::export_stills(&cfg.out)?;
    }

    println!(
        "\n[2/5] Running {}-Ion Parallel Ensemble (@ {:.1} deg, bunch={})...",
        cfg.ensemble_ions, cfg.angle_deg, cfg.bunch_size
    );
    let ens = solver::run_ensemble(
        cfg,
        &snap,
        &pairs,
        cfg.angle_deg,
        cfg.azimuth_deg,
        cfg.voltage_kv,
        cfg.ensemble_ions,
        None,
    );
    output::write_timeseries_csv(&format!("{}/ensemble_10k_timeseries.csv", cfg.out), &ens)?;
    output::write_probabilities_and_depth_csv(&cfg.out, &ens)?;
    if cfg.movie {
        movie::render_ensemble_video(&cfg.out)?;
    }
    println!(
        "  Probabilities -> Diff {:.2}% | Trap {:.2}% (CrN:{}, FeN:{}) | Refl {:.2}% | Dev {:.2}% | Sput {:.2}%",
        ens.diffuse_pct,
        ens.trap_pct,
        ens.crn_compounds,
        ens.fen_compounds,
        ens.reflect_pct,
        ens.deviate_pct,
        ens.sputter_pct
    );

    println!(
        "\n[3/5] Running Incident Angle Optimization Sweep (0..90 deg, {} ions/angle)...",
        cfg.sweep_ions_per_angle
    );
    let sweep = analysis::run_angle_sweep(cfg, &snap, &pairs);
    output::write_sweep_outputs(&cfg.out, &sweep)?;
    println!(
        "  Optimal Angle: {:.2} deg (Hardening Eff = {:.2}%)",
        sweep.model_fit.optimal_angle_deg, sweep.model_fit.max_hardening_pct
    );
    println!("  Formula      : {}", sweep.model_fit.formula_text);

    let dose_opt = if !cfg.skip_dose {
        println!(
            "\n[4/5] Running Sequential Cumulative-Dose Fluence Evolution ({} consecutive ions)...",
            cfg.dose_ions
        );
        let dose = solver::run_sequential_dose(cfg, &snap, &pairs);
        output::write_dose_csv(&cfg.out, &dose)?;
        println!(
            "  Final Fluence: {:.2}x10^15 ions/cm^2 -> Retained N: {} ({:.2} at.%) | CrN: {} | Sputtered Metal: {}",
            dose.final_fluence_1e15_cm2,
            dose.final_retained_n,
            dose.final_nitrogen_at_pct,
            dose.final_crn_bonds,
            dose.final_sputtered_metal
        );
        Some(dose)
    } else {
        println!("\n[4/5] Sequential Cumulative-Dose skipped (--skip-dose).");
        None
    };

    println!("\n[5/5] Writing Journal-Grade Summary & Rendering 8 Q1 PNG + SVG Figures...");
    output::write_summary(
        &cfg.out,
        cfg,
        Some(&single),
        Some(&ens),
        Some(&sweep),
        dose_opt.as_ref(),
        t0.elapsed().as_secs_f64(),
    )?;
    plot::draw_all(&cfg.out)?;

    println!("\nAll results written to {}/ in {:.2} s", cfg.out, t0.elapsed().as_secs_f64());
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        print!("{}", config::HELP);
        return;
    };

    let res: Result<(), Box<dyn std::error::Error>> = (|| {
        if cmd == "help" || cmd == "--help" || cmd == "-h" {
            print!("{}", config::HELP);
            return Ok(());
        }
        let cfg = Config::parse(&args[1..])?;
        rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.threads)
            .build_global()
            .ok();
        println!(
            "[Rayon Runtime] Active worker threads: {} (requested: {})",
            rayon::current_num_threads(),
            cfg.threads
        );

        match cmd.as_str() {
            "run" => run_full_pipeline(&cfg),
            "single" => {
                std::fs::create_dir_all(&cfg.out)?;
                let pairs = PairTable::new();
                let snap = solver::equilibrate_substrate(&cfg, &pairs);
                let (single, movie_opt) = solver::run_single_ion(&cfg, &snap, &pairs, cfg.angle_deg, cfg.movie);
                output::write_timeseries_csv(&format!("{}/single_ion_timeseries.csv", cfg.out), &single)?;
                if let Some(ref m) = movie_opt {
                    movie::save_movie_bin(m, &format!("{}/movie.bin", cfg.out))?;
                    movie::render_all(&cfg.out)?;
                    movie::export_stills(&cfg.out)?;
                }
                output::write_summary(&cfg.out, &cfg, Some(&single), None, None, None, 0.0)?;
                plot::draw_all(&cfg.out)
            }
            "ensemble" => {
                std::fs::create_dir_all(&cfg.out)?;
                let pairs = PairTable::new();
                let snap = solver::equilibrate_substrate(&cfg, &pairs);
                let ens = solver::run_ensemble(
                    &cfg,
                    &snap,
                    &pairs,
                    cfg.angle_deg,
                    cfg.azimuth_deg,
                    cfg.voltage_kv,
                    cfg.ensemble_ions,
                    None,
                );
                output::write_timeseries_csv(&format!("{}/ensemble_10k_timeseries.csv", cfg.out), &ens)?;
                output::write_probabilities_and_depth_csv(&cfg.out, &ens)?;
                if cfg.movie {
                    movie::render_ensemble_video(&cfg.out)?;
                }
                output::write_summary(&cfg.out, &cfg, None, Some(&ens), None, None, 0.0)?;
                plot::draw_all(&cfg.out)
            }
            "ensemble-part" => solver::run_ensemble_part(&cfg),
            "merge-ensemble" => solver::merge_ensemble_parts(&cfg),
            "sweep" => {
                std::fs::create_dir_all(&cfg.out)?;
                let pairs = PairTable::new();
                let snap = solver::equilibrate_substrate(&cfg, &pairs);
                let sw = analysis::run_angle_sweep(&cfg, &snap, &pairs);
                output::write_sweep_outputs(&cfg.out, &sw)?;
                output::write_summary(&cfg.out, &cfg, None, None, Some(&sw), None, 0.0)?;
                plot::draw_all(&cfg.out)
            }
            "trials" => trials::run_trials_batch(&cfg),
            "aggregate-trials" => trials::aggregate_trials(&cfg),
            "dose" => {
                std::fs::create_dir_all(&cfg.out)?;
                let pairs = PairTable::new();
                let snap = solver::equilibrate_substrate(&cfg, &pairs);
                let d = solver::run_sequential_dose(&cfg, &snap, &pairs);
                output::write_dose_csv(&cfg.out, &d)?;
                output::write_summary(&cfg.out, &cfg, None, None, None, Some(&d), 0.0)?;
                plot::draw_all(&cfg.out)
            }
            "optimize" => optimize::run_global_optimization(&cfg),
            "check" => {
                if check::run_self_tests(&cfg) {
                    Ok(())
                } else {
                    Err("self-test failed".into())
                }
            }
            "validate" => validate::run_validation(&cfg),
            "validate-case" => validate::run_validation_case(&cfg),
            "merge-validate" => validate::merge_validation(&cfg),
            "sweep-angle" => analysis::run_single_sweep_angle(&cfg),
            "merge-sweep" => {
                let sw = analysis::merge_sweep_angles(&cfg)?;
                output::write_summary(&cfg.out, &cfg, None, None, Some(&sw), None, 0.0)?;
                plot::draw_all(&cfg.out)
            }
            "opt-doe-point" => optimize::run_opt_doe_point(&cfg),
            "opt-r1" => optimize::run_opt_round1(&cfg),
            "opt-verify-case" => optimize::run_opt_verify_case(&cfg),
            "opt-finalize" => optimize::run_opt_finalize(&cfg),
            "plot" => plot::draw_all(&cfg.out),
            "view" => {
                movie::render_all(&cfg.out)?;
                movie::render_ensemble_video(&cfg.out)
            }
            "stills" => movie::export_stills(&cfg.out),
            "cinema" => cinema::render_full_process_cinema(&cfg),
            other => Err(format!("unknown command '{other}'\n\n{}", config::HELP).into()),
        }
    })();

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
