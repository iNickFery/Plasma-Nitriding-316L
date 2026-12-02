//! Simulation configuration and zero-dependency CLI parser for the v4.1 (10/10 physics)
//! 1440-atom AISI 316L plasma nitriding MD simulator.

#[derive(Clone, Debug)]
pub struct Config {
    pub out: String,
    /// Input directory containing batch CSVs for `aggregate-trials`.
    pub in_dir: String,
    /// Starting 1-based trial ID for `trials` batch execution (default: 1).
    pub trial_start: usize,
    /// Number of independent trials in this runner batch (default: 40 per runner -> 20 runners = 800 trials).
    pub trial_count: usize,
    /// Zero-based case/point index for parallel GitHub Actions matrix workers (`validate-case`, `opt-doe-point`, `opt-verify-case`).
    pub case_id: usize,
    /// FCC supercell dimensions (default 6 x 6 x 10 = 1440 atoms, 20 atomic layers along [001]).
    pub cells_x: usize,
    pub cells_y: usize,
    pub cells_z: usize,
    /// Negative bias voltage applied to the steel target in kV (default: 10.0 kV).
    pub voltage_kv: f64,
    /// Initial N+ ion height above the top steel surface in Angstroms (default: 5.0 A).
    pub height_a: f64,
    /// Target thermostat temperature in Kelvin (default: 300.0 K).
    pub target_temp_k: f64,
    /// Hard safety clamp temperature in Kelvin (default: 500.0 K).
    pub temp_clamp_k: f64,
    /// Chamber base vacuum pressure in bar (default: 1e-4 bar, collisionless flight).
    pub vacuum_bar: f64,
    /// Polar incident angle in degrees relative to [001] normal (0 = normal, 90 = parallel).
    pub angle_deg: f64,
    /// Azimuthal angle in degrees (0 = toward [101], 45 = toward [111]).
    pub azimuth_deg: f64,
    /// Secondary Y-axis beam/crystal tilt angle in degrees (default: 0.0 deg).
    pub tilt_y_deg: f64,
    /// Plasma ion beam full-cone angular divergence in degrees (default: 1.6 deg).
    pub beam_div_deg: f64,
    /// Total number of N+ ions for the parallel statistical ensemble run (default: 10,000).
    pub ensemble_ions: usize,
    /// Concurrent N+ ions per plasma micro-bunch (models long-range Debye-Coulomb repulsion).
    pub bunch_size: usize,
    /// Ions per validation case on the 1440-atom crystal (default: 3000; 5000 for publication).
    pub validate_ions: usize,
    /// Ions per angle during the angular optimization sweep (default: 4000; 10000 for publication).
    pub sweep_ions_per_angle: usize,
    /// Sequential cumulative-dose ions fired onto the same evolving 1440-atom crystal (default: 120).
    pub dose_ions: usize,
    /// Per-ion cascade + thermal quench duration in sequential cumulative-dose mode (fs).
    pub dose_step_fs: f64,
    /// MD trajectory duration per impact/bunch in femtoseconds (default: 300 fs).
    pub duration_fs: f64,
    /// Number of strictly uniform time-series sampling points per ensemble trajectory.
    pub sample_points: usize,
    /// High-resolution uniform 3D movie frame count (default: 300 frames -> 10.0s @ 30fps).
    pub movie_frames: usize,
    /// High-resolution uniform 3D movie duration in fs (default: 150.0 fs -> exact 0.500 fs/frame).
    pub movie_duration_fs: f64,
    /// Thermal equilibration duration before capturing the shared substrate snapshot (fs).
    pub equil_fs: f64,
    /// Initial MD Latin-Hypercube DoE points to calibrate the closed-loop RBF surrogate.
    pub opt_doe_points: usize,
    /// Ions simulated per MD DoE anchor point during closed-loop surrogate calibration.
    pub opt_doe_ions: usize,
    /// Number of active-learning infill / Pareto regimes verified in full MD during `optimize`.
    pub opt_verify_top: usize,
    /// Ions per regime during `optimize` MD verification.
    pub opt_verify_ions: usize,
    /// Generate movie.bin, viewer.html, movie.gif, movie.mp4, still_*.png & .xyz.
    pub movie: bool,
    /// Skip sequential cumulative-dose stage inside `run` (for faster tests).
    pub skip_dose: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Rayon worker threads.
    pub threads: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            out: "results".into(),
            in_dir: "all_batches".into(),
            trial_start: 1,
            trial_count: 40,
            case_id: 0,
            cells_x: 6,
            cells_y: 6,
            cells_z: 10, // 6 * 6 * 10 * 4 = 1440 atoms
            voltage_kv: 10.0,
            height_a: 5.0,
            target_temp_k: 300.0,
            temp_clamp_k: 500.0,
            vacuum_bar: 1.0e-4,
            angle_deg: 0.0,
            azimuth_deg: 0.0,
            tilt_y_deg: 0.0,
            beam_div_deg: 1.6,
            ensemble_ions: 10_000,
            bunch_size: 20,
            validate_ions: 3_000,
            sweep_ions_per_angle: 4_000,
            dose_ions: 160,
            dose_step_fs: 110.0,
            duration_fs: 300.0,
            sample_points: 100,
            movie_frames: 300,
            movie_duration_fs: 150.0,
            equil_fs: 120.0,
            opt_doe_points: 20,
            opt_doe_ions: 500,
            opt_verify_top: 5,
            opt_verify_ions: 2_000,
            movie: true,
            skip_dose: false,
            seed: 2026_1201,
            threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
        }
    }
}

impl Config {
    pub fn atom_count(&self) -> usize {
        self.cells_x * self.cells_y * self.cells_z * 4
    }

    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut cfg = Self::default();
        let mut i = 0usize;
        while i < args.len() {
            let flag = args[i].as_str();
            let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
                *idx += 1;
                args.get(*idx)
                    .cloned()
                    .ok_or_else(|| format!("missing value for {name}"))
            };
            let parse_f64 = |idx: &mut usize, name: &str| -> Result<f64, String> {
                let s = next_val(idx, name)?;
                s.parse::<f64>()
                    .map_err(|_| format!("invalid float '{s}' for {name}"))
            };
            let parse_usize = |idx: &mut usize, name: &str| -> Result<usize, String> {
                let s = next_val(idx, name)?;
                s.parse::<usize>()
                    .map_err(|_| format!("invalid integer '{s}' for {name}"))
            };
            let parse_u64 = |idx: &mut usize, name: &str| -> Result<u64, String> {
                let s = next_val(idx, name)?;
                s.parse::<u64>()
                    .map_err(|_| format!("invalid u64 '{s}' for {name}"))
            };

            match flag {
                "--out" => cfg.out = next_val(&mut i, "--out")?,
                "--in-dir" => cfg.in_dir = next_val(&mut i, "--in-dir")?,
                "--trial-start" => cfg.trial_start = parse_usize(&mut i, "--trial-start")?.max(1),
                "--trial-count" => cfg.trial_count = parse_usize(&mut i, "--trial-count")?.clamp(1, 5000),
                "--case-id" => cfg.case_id = parse_usize(&mut i, "--case-id")?,
                "--cells-x" => cfg.cells_x = parse_usize(&mut i, "--cells-x")?.clamp(3, 32),
                "--cells-y" => cfg.cells_y = parse_usize(&mut i, "--cells-y")?.clamp(3, 32),
                "--cells-z" => cfg.cells_z = parse_usize(&mut i, "--cells-z")?.clamp(3, 200),
                "--voltage-kv" => cfg.voltage_kv = parse_f64(&mut i, "--voltage-kv")?.clamp(0.1, 100.0),
                "--height-a" => cfg.height_a = parse_f64(&mut i, "--height-a")?.clamp(1.0, 30.0),
                "--temp-k" => cfg.target_temp_k = parse_f64(&mut i, "--temp-k")?.clamp(50.0, 1200.0),
                "--temp-clamp-k" => cfg.temp_clamp_k = parse_f64(&mut i, "--temp-clamp-k")?.clamp(200.0, 2500.0),
                "--vacuum-bar" => cfg.vacuum_bar = parse_f64(&mut i, "--vacuum-bar")?.clamp(1e-9, 1.0),
                "--angle-deg" => cfg.angle_deg = parse_f64(&mut i, "--angle-deg")?.clamp(0.0, 90.0),
                "--azimuth-deg" => cfg.azimuth_deg = parse_f64(&mut i, "--azimuth-deg")?.clamp(0.0, 90.0),
                "--tilt-y-deg" => cfg.tilt_y_deg = parse_f64(&mut i, "--tilt-y-deg")?.clamp(-45.0, 45.0),
                "--beam-div-deg" => cfg.beam_div_deg = parse_f64(&mut i, "--beam-div-deg")?.clamp(0.0, 25.0),
                "--ensemble-ions" => cfg.ensemble_ions = parse_usize(&mut i, "--ensemble-ions")?.max(1),
                "--bunch-size" => cfg.bunch_size = parse_usize(&mut i, "--bunch-size")?.clamp(1, 100),
                "--validate-ions" => cfg.validate_ions = parse_usize(&mut i, "--validate-ions")?.clamp(100, 20_000),
                "--sweep-ions" => cfg.sweep_ions_per_angle = parse_usize(&mut i, "--sweep-ions")?.max(20),
                "--dose-ions" => cfg.dose_ions = parse_usize(&mut i, "--dose-ions")?.clamp(5, 2000),
                "--dose-step-fs" => cfg.dose_step_fs = parse_f64(&mut i, "--dose-step-fs")?.clamp(30.0, 600.0),
                "--duration-fs" => cfg.duration_fs = parse_f64(&mut i, "--duration-fs")?.clamp(40.0, 5000.0),
                "--sample-points" => cfg.sample_points = parse_usize(&mut i, "--sample-points")?.clamp(16, 600),
                "--movie-frames" => cfg.movie_frames = parse_usize(&mut i, "--movie-frames")?.clamp(30, 1200),
                "--movie-duration-fs" => cfg.movie_duration_fs = parse_f64(&mut i, "--movie-duration-fs")?.clamp(30.0, 2000.0),
                "--equil-fs" => cfg.equil_fs = parse_f64(&mut i, "--equil-fs")?.clamp(10.0, 2000.0),
                "--opt-doe-points" => cfg.opt_doe_points = parse_usize(&mut i, "--opt-doe-points")?.clamp(8, 32),
                "--opt-doe-ions" => cfg.opt_doe_ions = parse_usize(&mut i, "--opt-doe-ions")?.clamp(40, 2000),
                "--opt-verify-top" => cfg.opt_verify_top = parse_usize(&mut i, "--opt-verify-top")?.clamp(1, 6),
                "--opt-verify-ions" => cfg.opt_verify_ions = parse_usize(&mut i, "--opt-verify-ions")?.clamp(40, 20_000),
                "--seed" => cfg.seed = parse_u64(&mut i, "--seed")?,
                "--threads" => cfg.threads = parse_usize(&mut i, "--threads")?.max(1),
                "--no-movie" => cfg.movie = false,
                "--skip-dose" => cfg.skip_dose = true,
                other => return Err(format!("unknown option '{other}'\n\n{HELP}")),
            }
            i += 1;
        }
        if cfg.temp_clamp_k <= cfg.target_temp_k {
            cfg.temp_clamp_k = cfg.target_temp_k + 200.0;
        }
        Ok(cfg)
    }
}

pub const HELP: &str = "\
plasma_nitriding_316l v4.1 - Many-Body EAM-ZBL + Oen-Robinson MD Simulator & Closed-Loop 8D L-SHADE Studio

USAGE:
    plasma_nitriding_316l run       [options]   full pipeline: single -> 10k ensemble -> sweep -> dose -> 3D movie -> 8 Q1 plots
    plasma_nitriding_316l single    [options]   high-resolution single N+ impact + movie.bin / viewer.html / .xyz
    plasma_nitriding_316l ensemble       [options]   10,000-ion parallel micro-bunch ensemble at --angle-deg
    plasma_nitriding_316l ensemble-part  --case-id K --out DIR  run 1 of 20 parallel 10k-ion ensemble shards
    plasma_nitriding_316l merge-ensemble --in-dir IN --out DIR  merge 20 ensemble shards + Figs 1,3,5 + anim video
    plasma_nitriding_316l sweep     [options]   incident angle optimization sweep (0..90 deg) + analytical fit
    plasma_nitriding_316l trials    [options]   run N independent 1440-atom repeat trials (default 40/runner x 20 runners = 800 trials)
    plasma_nitriding_316l aggregate-trials --in-dir DIR --out OUT  merge & audit all 800 trials + Q1 Figs 9-10
    plasma_nitriding_316l dose      [options]   sequential cumulative-dose nitriding evolution on one evolving 1440-atom crystal
    plasma_nitriding_316l optimize  [options]   closed-loop MD-calibrated RBF Surrogate + 8D L-SHADE + Active Learning infill
    plasma_nitriding_316l check     [options]   20-test Many-Body EAM-ZBL & Oen-Robinson physics self-test suite
    plasma_nitriding_316l validate       --out DIR              1440-atom high-precision validation (all 8 cases)
    plasma_nitriding_316l validate-case  --case-id K --out DIR  run 1 of 8 validation cases (parallel runner worker)
    plasma_nitriding_316l merge-validate --in-dir IN --out DIR  merge all 8 validation cases into validation.{csv,md}
    plasma_nitriding_316l sweep-angle    --angle-deg A --out D  run 1 sweep angle on a dedicated runner
    plasma_nitriding_316l merge-sweep    --in-dir IN --out DIR  merge 9 sweep angles + fit analytical channeling law
    plasma_nitriding_316l opt-doe-point  --case-id K --out DIR  run 1 LHS MD DoE anchor point (20 parallel runners)
    plasma_nitriding_316l opt-r1         --in-dir IN --out DIR  fit Round 1 RBF + L-SHADE -> infill_plan.csv
    plasma_nitriding_316l opt-verify-case --case-id K --in-dir IN --out DIR  verify 1 infill regime in MD (5 runners)
    plasma_nitriding_316l opt-finalize   --in-dir IN --out DIR  refit closed-loop RBF + Round 2 L-SHADE + Figs 6-7
    plasma_nitriding_316l plot      --out DIR   redraw all 8 Q1 PNG & SVG figures from CSV files in DIR
    plasma_nitriding_316l view      --out DIR   rebuild viewer.html, movie.gif and movie.mp4 from movie.bin
    plasma_nitriding_316l stills    --out DIR   export 5 HD 1280x720 3D PNG keyframes from movie.bin
    plasma_nitriding_316l cinema    --in-dir BUNDLE --out OUT  render 5-minute (300s) Full-HD 1920x1080 7-chapter documentary MP4

OPTIONS (defaults in brackets):
    --out DIR             output directory [results]
    --in-dir DIR          input directory for `aggregate-trials` [all_batches]
    --trial-start N       1-based start trial ID for `trials` [1]
    --trial-count N       number of independent trials in this batch [40]
    --case-id K           0-based matrix case index for distributed workers [0]
    --cells-x / y / z N   FCC supercell unit cells [6 / 6 / 10 => 1440 atoms]
    --voltage-kv V        negative target bias voltage in kV [10.0]
    --height-a H          initial N+ ion height above surface in Angstroms [5.0]
    --temp-k T            target thermostat temperature in K [300.0]
    --temp-clamp-k T      hard temperature clamp threshold in K [500.0]
    --vacuum-bar P        chamber base vacuum pressure in bar [1e-4]
    --angle-deg A         polar incident angle relative to [001] normal [0.0]
    --azimuth-deg A       azimuthal angle (0=[101] plane, 45=[111] plane) [0.0]
    --tilt-y-deg T        secondary Y-axis crystal/beam tilt in deg [-45..45, default 0.0]
    --beam-div-deg D      plasma beam angular divergence cone in deg [0..25, default 1.6]
    --ensemble-ions N     total N+ ions in parallel ensemble [10000]
    --bunch-size N        simultaneous N+ ions per plasma micro-bunch [20]
    --validate-ions N     ions per case in 1440-atom validation [3000]
    --sweep-ions N        ions simulated per angle in sweep [4000]
    --dose-ions N         sequential ions in cumulative-dose mode [160]
    --dose-step-fs T      cascade + relaxation window per sequential ion [110.0]
    --duration-fs T       simulation duration per impact/bunch in fs [300.0]
    --sample-points N     strictly uniform ensemble time-series sample count [100]
    --movie-frames N      strictly uniform 3D movie frame count [300]
    --movie-duration-fs T 3D movie physical duration in fs [150.0 -> 0.500 fs/frame]
    --equil-fs T          substrate thermal equilibration duration in fs [120.0]
    --opt-doe-points N    MD Latin-Hypercube anchor points for RBF calibration [20]
    --opt-doe-ions N      ions per MD DoE anchor point [500]
    --opt-verify-top N    Pareto infill regimes verified in full MD [5]
    --opt-verify-ions N   ions per active-learning verification regime [2000]
    --seed S              deterministic PRNG seed [20261201]
    --threads N           Rayon worker threads [all cores]
    --no-movie            skip recording movie.bin, viewer.html, movie.gif and movie.mp4
    --skip-dose           skip sequential cumulative-dose stage during `run`
";
