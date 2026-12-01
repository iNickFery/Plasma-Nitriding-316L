//! Closed-Loop MD-Calibrated 5D Global Process Optimizer (v2.0):
//! - Phase 0 (MD DoE): Evaluates a stratified Latin-Hypercube Design of Experiments directly
//!   in real 1440-atom Many-Body EAM-ZBL MD across `(angle_deg, azimuth_deg, voltage_kv, temp_k, bunch_size)`.
//! - Phase 1 (RBF Calibration + L-SHADE Round 1): Fits regularized Multiquadric Radial Basis Function
//!   (RBF + linear trend) surrogates directly to the real MD outputs (Efficiency, Sputter, CrN yield),
//!   then runs 5D L-SHADE (`DE/current-to-pbest/1/bin` + archive + Lehmer memory + LPSR) + Nelder-Mead.
//! - Phase 2 (Active Learning Infill): Evaluates the top predicted Pareto anchors + canonical regimes
//!   in high-statistics real 1440-atom MD, measures Surrogate-vs-MD MAE, appends the new MD data
//!   into the RBF training set, refits the closed-loop surrogate, and executes Round 2 L-SHADE
//!   + NSGA-II Crowding-Distance Pareto extraction + 5D Sensitivity Ranking.

use crate::config::Config;
use crate::physics::{PairTable, Rng64};
use crate::solver::{EquilibratedSnapshot, equilibrate_substrate, run_ensemble};
use rayon::prelude::*;
use std::array;
use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufWriter, Write};

const DIM: usize = 5;

const PARAM_NAMES: [&str; DIM] = [
    "angle_deg",
    "azimuth_deg",
    "voltage_kv",
    "temp_k",
    "bunch_size",
];

const PARAM_UNITS: [&str; DIM] = ["deg", "deg", "kV", "K", "ions/bunch"];

#[derive(Clone, Debug)]
struct Bounds {
    lo: [f64; DIM],
    hi: [f64; DIM],
}

impl Bounds {
    fn standard() -> Self {
        Self {
            lo: [0.0, 0.0, 1.5, 280.0, 1.0],
            hi: [80.0, 45.0, 15.0, 480.0, 40.0],
        }
    }

    fn clamp(&self, x: &mut [f64; DIM]) {
        for (xi, (&lo, &hi)) in x.iter_mut().zip(self.lo.iter().zip(self.hi.iter())) {
            *xi = xi.clamp(lo, hi);
        }
    }

    fn repair_midpoint(&self, trial: &mut [f64; DIM], parent: &[f64; DIM]) {
        for ((t, &p), (&lo, &hi)) in trial
            .iter_mut()
            .zip(parent.iter())
            .zip(self.lo.iter().zip(self.hi.iter()))
        {
            if *t < lo {
                *t = 0.5 * (lo + p);
            } else if *t > hi {
                *t = 0.5 * (hi + p);
            }
            *t = t.clamp(lo, hi);
        }
    }

    #[inline]
    fn span(&self, d: usize) -> f64 {
        (self.hi[d] - self.lo[d]).max(1e-12)
    }

    #[inline]
    fn normalize(&self, x: &[f64; DIM]) -> [f64; DIM] {
        array::from_fn(|d| ((x[d] - self.lo[d]) / self.span(d)).clamp(0.0, 1.0))
    }
}

/// Real MD observation used to train & update the closed-loop RBF surrogate.
#[derive(Clone, Debug)]
struct MdSample {
    x: [f64; DIM],
    hardening_eff_pct: f64,
    sputter_pct: f64,
    crn_yield_pct: f64,
}

/// Pure-Rust regularized Multiquadric RBF + affine polynomial surrogate in normalized [0, 1]^5 space.
#[derive(Clone, Debug)]
struct RbfModel {
    centers: Vec<[f64; DIM]>,
    weights: Vec<f64>,
    poly: [f64; DIM + 1], // [b0, b1..b5]
    shape_c: f64,
}

impl RbfModel {
    fn fit(xs_norm: &[[f64; DIM]], ys: &[f64], shape_c: f64, ridge: f64) -> Self {
        let m = xs_norm.len();
        let p = DIM + 1;
        let sz = m + p;
        let mut a = vec![vec![0.0_f64; sz]; sz];
        let mut rhs = vec![0.0_f64; sz];

        // Fill kernel block Phi + ridge*I and polynomial constraint blocks P, P^T
        for i in 0..m {
            rhs[i] = ys[i];
            for j in 0..m {
                let mut d2 = 0.0;
                for d in 0..DIM {
                    let df = xs_norm[i][d] - xs_norm[j][d];
                    d2 += df * df;
                }
                let mut k_ij = (d2 + shape_c * shape_c).sqrt();
                if i == j {
                    k_ij += ridge;
                }
                a[i][j] = k_ij;
            }
            a[i][m] = 1.0;
            a[m][i] = 1.0;
            for d in 0..DIM {
                a[i][m + 1 + d] = xs_norm[i][d];
                a[m + 1 + d][i] = xs_norm[i][d];
            }
        }
        // Tiny diagonal stabilizer on lower-right block for bulletproof invertibility
        for (k, row) in a.iter_mut().enumerate().take(sz).skip(m) {
            row[k] = -1.0e-8;
        }

        let sol = solve_linear_system(a, rhs).unwrap_or_else(|| {
            let mean_y = ys.iter().sum::<f64>() / m.max(1) as f64;
            let mut v = vec![0.0; sz];
            v[m] = mean_y;
            v
        });

        let mut poly = [0.0_f64; DIM + 1];
        poly.copy_from_slice(&sol[m..sz]);

        Self {
            centers: xs_norm.to_vec(),
            weights: sol[..m].to_vec(),
            poly,
            shape_c,
        }
    }

    fn predict(&self, u: &[f64; DIM]) -> f64 {
        let mut val = self.poly[0];
        for (&pd, &ud) in self.poly[1..].iter().zip(u.iter()) {
            val += pd * ud;
        }
        for (c, &w) in self.centers.iter().zip(self.weights.iter()) {
            let mut d2 = 0.0;
            for d in 0..DIM {
                let df = u[d] - c[d];
                d2 += df * df;
            }
            val += w * (d2 + self.shape_c * self.shape_c).sqrt();
        }
        val
    }
}

/// Gaussian elimination with partial pivoting for small dense systems (sz <= 40).
fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > max_v {
                max_v = v;
                piv = r;
            }
        }
        if max_v < 1.0e-14 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for r in (col + 1)..n {
            let f = a[r][col] / diag;
            if f.abs() < 1e-18 {
                continue;
            }
            let piv_row = a[col].clone();
            for (cell, &pv) in a[r].iter_mut().zip(piv_row.iter()).skip(col) {
                *cell -= f * pv;
            }
            b[r] -= f * b[col];
        }
    }

    let mut x = vec![0.0_f64; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for c in (r + 1)..n {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Some(x)
}

#[derive(Clone, Debug)]
struct ClosedLoopSurrogate {
    bounds: Bounds,
    eff_rbf: RbfModel,
    sput_rbf: RbfModel,
    crn_rbf: RbfModel,
}

impl ClosedLoopSurrogate {
    fn fit(bounds: &Bounds, samples: &[MdSample]) -> Self {
        let xs_norm: Vec<[f64; DIM]> = samples.iter().map(|s| bounds.normalize(&s.x)).collect();
        let y_eff: Vec<f64> = samples.iter().map(|s| s.hardening_eff_pct).collect();
        let y_sput: Vec<f64> = samples.iter().map(|s| s.sputter_pct).collect();
        let y_crn: Vec<f64> = samples.iter().map(|s| s.crn_yield_pct).collect();

        Self {
            bounds: bounds.clone(),
            eff_rbf: RbfModel::fit(&xs_norm, &y_eff, 0.45, 2.0e-3),
            sput_rbf: RbfModel::fit(&xs_norm, &y_sput, 0.45, 2.0e-3),
            crn_rbf: RbfModel::fit(&xs_norm, &y_crn, 0.45, 2.0e-3),
        }
    }

    fn eval(&self, x: &[f64; DIM]) -> SurrogateCandidate {
        let u = self.bounds.normalize(x);
        let hardening_eff_pct = self.eff_rbf.predict(&u).clamp(0.0, 100.0);
        let sputter_pct = self.sput_rbf.predict(&u).clamp(0.0, 60.0);
        let crn_yield_pct = self.crn_rbf.predict(&u).clamp(0.0, 60.0);
        let score = hardening_eff_pct + 0.45 * crn_yield_pct - 1.35 * sputter_pct;

        SurrogateCandidate {
            x: *x,
            hardening_eff_pct,
            sputter_pct,
            crn_yield_pct,
            score,
        }
    }
}

#[derive(Clone, Debug)]
struct SurrogateCandidate {
    x: [f64; DIM],
    hardening_eff_pct: f64,
    sputter_pct: f64,
    crn_yield_pct: f64,
    score: f64,
}

#[derive(Clone, Debug)]
struct ConvergenceRecord {
    generation: usize,
    pop_size: usize,
    best_eff_pct: f64,
    best_sputter_pct: f64,
    best_score: f64,
    mean_f: f64,
    mean_cr: f64,
    pareto_size: usize,
}

#[derive(Clone, Debug)]
struct SensitivityEntry {
    dim: usize,
    name: &'static str,
    unit: &'static str,
    opt_val: f64,
    deff_norm: f64,
    dsput_norm: f64,
    importance_pct: f64,
}

fn latin_hypercube_init(n_pop: usize, bounds: &Bounds, rng: &mut Rng64) -> Vec<[f64; DIM]> {
    let mut xs = vec![[0.0_f64; DIM]; n_pop];
    let mut perm: Vec<usize> = (0..n_pop).collect();
    let inv_n = 1.0 / n_pop.max(1) as f64;
    for d in 0..DIM {
        rng.shuffle(&mut perm);
        let span = bounds.span(d);
        let lo = bounds.lo[d];
        for (row, &st) in xs.iter_mut().zip(perm.iter()) {
            row[d] = lo + (st as f64 + rng.next_f64()) * inv_n * span;
        }
    }
    xs
}

fn weighted_lehmer_mean(vals: &[f64], weights: &[f64]) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for (&v, &w) in vals.iter().zip(weights.iter()) {
        num += w * v * v;
        den += w * v;
    }
    if den > 1e-18 { num / den } else { 0.5 }
}

fn run_surrogate_lshade(
    surr: &ClosedLoopSurrogate,
    bounds: &Bounds,
    seed: u64,
) -> (SurrogateCandidate, Vec<SurrogateCandidate>, Vec<ConvergenceRecord>) {
    let n_init = 72usize;
    let n_min = 20usize;
    let generations = 140usize;
    let mem_size = 5usize;
    let p_best_frac = 0.16_f64;
    let mut rng = Rng64::new(seed);

    let init_xs = latin_hypercube_init(n_init, bounds, &mut rng);
    let mut pop: Vec<SurrogateCandidate> = init_xs.par_iter().map(|x| surr.eval(x)).collect();

    let mut mem_f = vec![0.55_f64; mem_size];
    let mut mem_cr = vec![0.75_f64; mem_size];
    let mut mem_ptr = 0usize;
    let mut ext_archive: Vec<[f64; DIM]> = Vec::with_capacity(n_init * 2);
    let mut pareto_pool: Vec<SurrogateCandidate> = pop.clone();
    let mut history = Vec::with_capacity(generations);

    for gen_idx in 0..generations {
        let cur_n = pop.len();
        let mut order: Vec<usize> = (0..cur_n).collect();
        order.sort_by(|&a, &b| pop[b].score.partial_cmp(&pop[a].score).unwrap_or(Ordering::Equal));
        let p_count = ((cur_n as f64 * p_best_frac).round() as usize).clamp(2, cur_n);

        let mut trial_xs = Vec::with_capacity(cur_n);
        let mut f_samples = Vec::with_capacity(cur_n);
        let mut cr_samples = Vec::with_capacity(cur_n);

        for (i, parent) in pop.iter().enumerate() {
            let m_idx = rng.usize_below(mem_size);
            let cr_i = rng.normal(mem_cr[m_idx], 0.10).clamp(0.0, 1.0);
            let mut f_i = rng.cauchy(mem_f[m_idx], 0.10);
            let mut tries = 0usize;
            while f_i <= 0.0 && tries < 16 {
                f_i = rng.cauchy(mem_f[m_idx], 0.10);
                tries += 1;
            }
            f_i = if f_i <= 0.0 { 0.35 } else { f_i.min(1.0) };

            let pbest_x = pop[order[rng.usize_below(p_count)]].x;
            let mut r1 = rng.usize_below(cur_n);
            while r1 == i {
                r1 = rng.usize_below(cur_n);
            }
            let pool_len = cur_n + ext_archive.len();
            let mut r2 = rng.usize_below(pool_len);
            while r2 == i || r2 == r1 {
                r2 = rng.usize_below(pool_len);
            }
            let x_r1 = pop[r1].x;
            let x_r2 = if r2 < cur_n {
                pop[r2].x
            } else {
                ext_archive[r2 - cur_n]
            };

            let j_rand = rng.usize_below(DIM);
            let px = parent.x;
            let mut trial: [f64; DIM] = array::from_fn(|d| {
                if d == j_rand || rng.next_f64() < cr_i {
                    px[d] + f_i * (pbest_x[d] - px[d]) + f_i * (x_r1[d] - x_r2[d])
                } else {
                    px[d]
                }
            });
            bounds.repair_midpoint(&mut trial, &px);
            trial_xs.push(trial);
            f_samples.push(f_i);
            cr_samples.push(cr_i);
        }

        let trials: Vec<SurrogateCandidate> = trial_xs.par_iter().map(|x| surr.eval(x)).collect();
        let (mut sf, mut scr, mut sdf) = (Vec::new(), Vec::new(), Vec::new());

        for (i, cand) in trials.iter().enumerate() {
            if cand.score >= pop[i].score {
                let df = cand.score - pop[i].score;
                if df > 1e-9 {
                    ext_archive.push(pop[i].x);
                    sf.push(f_samples[i]);
                    scr.push(cr_samples[i]);
                    sdf.push(df);
                }
                pop[i] = cand.clone();
                if gen_idx.is_multiple_of(6) || df > 0.15 {
                    pareto_pool.push(cand.clone());
                }
            } else if gen_idx.is_multiple_of(10) && cand.sputter_pct < pop[i].sputter_pct - 0.1 {
                pareto_pool.push(cand.clone());
            }
        }

        if !sf.is_empty() {
            let w_sum: f64 = sdf.iter().sum();
            let weights: Vec<f64> = if w_sum > 1e-18 {
                sdf.iter().map(|&d| d / w_sum).collect()
            } else {
                vec![1.0 / sf.len() as f64; sf.len()]
            };
            mem_f[mem_ptr] = weighted_lehmer_mean(&sf, &weights).clamp(0.10, 0.98);
            mem_cr[mem_ptr] = weighted_lehmer_mean(&scr, &weights).clamp(0.05, 0.99);
            mem_ptr = (mem_ptr + 1) % mem_size;
        }

        let frac_done = (gen_idx + 1) as f64 / generations as f64;
        let target_n = (n_init as f64 - frac_done * (n_init - n_min) as f64)
            .round()
            .clamp(n_min as f64, n_init as f64) as usize;
        if target_n < pop.len() {
            pop.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
            pop.truncate(target_n);
        }
        let max_arch = (pop.len() * 3) / 2;
        while ext_archive.len() > max_arch {
            let rm = rng.usize_below(ext_archive.len());
            ext_archive.swap_remove(rm);
        }
        if pareto_pool.len() > 500 {
            pareto_pool = extract_crowded_pareto(&pareto_pool, 72);
        }

        let best_now = pop
            .iter()
            .max_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(Ordering::Equal))
            .expect("non-empty pop");
        history.push(ConvergenceRecord {
            generation: gen_idx + 1,
            pop_size: pop.len(),
            best_eff_pct: best_now.hardening_eff_pct,
            best_sputter_pct: best_now.sputter_pct,
            best_score: best_now.score,
            mean_f: mem_f.iter().sum::<f64>() / mem_size as f64,
            mean_cr: mem_cr.iter().sum::<f64>() / mem_size as f64,
            pareto_size: pareto_pool.len(),
        });
    }

    pareto_pool.extend(pop.iter().cloned());
    let pre_pareto = extract_crowded_pareto(&pareto_pool, 36);

    let mut seeds: Vec<(f64, [f64; DIM])> = Vec::new();
    if let Some(w) = pop
        .iter()
        .max_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(Ordering::Equal))
    {
        seeds.push((1.35, w.x));
    }
    if let Some(w) = pre_pareto.iter().max_by(|a, b| {
        a.hardening_eff_pct
            .partial_cmp(&b.hardening_eff_pct)
            .unwrap_or(Ordering::Equal)
    }) {
        seeds.push((0.35, w.x));
    }
    if let Some(w) = pre_pareto.iter().min_by(|a, b| {
        a.sputter_pct
            .partial_cmp(&b.sputter_pct)
            .unwrap_or(Ordering::Equal)
    }) {
        seeds.push((3.0, w.x));
    }

    let polished: Vec<SurrogateCandidate> = seeds
        .par_iter()
        .map(|&(sput_w, start_x)| nelder_mead_polish_5d(surr, bounds, &start_x, sput_w))
        .collect();

    pareto_pool.extend(polished.iter().cloned());
    let final_pareto = extract_crowded_pareto(&pareto_pool, 32);
    let global_best = polished
        .into_iter()
        .chain(pop)
        .max_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(Ordering::Equal))
        .expect("non-empty candidates");

    (global_best, final_pareto, history)
}

fn nelder_mead_polish_5d(
    surr: &ClosedLoopSurrogate,
    bounds: &Bounds,
    start: &[f64; DIM],
    sputter_penalty: f64,
) -> SurrogateCandidate {
    let eval_obj = |x: &[f64; DIM]| -> (f64, SurrogateCandidate) {
        let mut xc = *x;
        bounds.clamp(&mut xc);
        let c = surr.eval(&xc);
        let obj = c.hardening_eff_pct + 0.45 * c.crn_yield_pct - sputter_penalty * c.sputter_pct;
        (obj, c)
    };

    let mut simplex = Vec::with_capacity(DIM + 1);
    let (f0, c0) = eval_obj(start);
    simplex.push((*start, f0, c0));
    for d in 0..DIM {
        let mut v = *start;
        let step = 0.05 * bounds.span(d);
        v[d] = if v[d] + step <= bounds.hi[d] {
            v[d] + step
        } else {
            (v[d] - step).max(bounds.lo[d])
        };
        let (fv, cv) = eval_obj(&v);
        simplex.push((v, fv, cv));
    }

    for _ in 0..140 {
        simplex.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        if (simplex[0].1 - simplex[DIM].1).abs() < 1e-7 {
            break;
        }
        let mut centroid = [0.0; DIM];
        for (vx, _, _) in simplex.iter().take(DIM) {
            for (cd, &vd) in centroid.iter_mut().zip(vx.iter()) {
                *cd += vd;
            }
        }
        for cd in &mut centroid {
            *cd /= DIM as f64;
        }

        let worst_x = simplex[DIM].0;
        let mut xr: [f64; DIM] = array::from_fn(|d| centroid[d] + (centroid[d] - worst_x[d]));
        bounds.clamp(&mut xr);
        let (fr, cr) = eval_obj(&xr);

        if fr > simplex[0].1 {
            let mut xe: [f64; DIM] = array::from_fn(|d| centroid[d] + 2.0 * (xr[d] - centroid[d]));
            bounds.clamp(&mut xe);
            let (fe, ce) = eval_obj(&xe);
            simplex[DIM] = if fe > fr { (xe, fe, ce) } else { (xr, fr, cr) };
        } else if fr >= simplex[DIM - 1].1 {
            simplex[DIM] = (xr, fr, cr);
        } else {
            let ref_x = if fr > simplex[DIM].1 { &xr } else { &worst_x };
            let mut xc: [f64; DIM] = array::from_fn(|d| centroid[d] + 0.5 * (ref_x[d] - centroid[d]));
            bounds.clamp(&mut xc);
            let (fc, cc) = eval_obj(&xc);
            if fc > simplex[DIM].1.max(fr) {
                simplex[DIM] = (xc, fc, cc);
            } else {
                let bx = simplex[0].0;
                for v in simplex.iter_mut().skip(1) {
                    let cur = v.0;
                    let mut xs: [f64; DIM] = array::from_fn(|d| bx[d] + 0.5 * (cur[d] - bx[d]));
                    bounds.clamp(&mut xs);
                    let (fs, cs) = eval_obj(&xs);
                    *v = (xs, fs, cs);
                }
            }
        }
    }
    simplex.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    simplex[0].2.clone()
}

fn extract_crowded_pareto(
    candidates: &[SurrogateCandidate],
    max_points: usize,
) -> Vec<SurrogateCandidate> {
    let mut front: Vec<SurrogateCandidate> = Vec::new();
    for (i, a) in candidates.iter().enumerate() {
        let dominated = candidates.iter().enumerate().any(|(j, b)| {
            i != j
                && b.hardening_eff_pct >= a.hardening_eff_pct
                && b.sputter_pct <= a.sputter_pct
                && (b.hardening_eff_pct > a.hardening_eff_pct + 1e-5
                    || b.sputter_pct < a.sputter_pct - 1e-5)
        });
        let dup = front.iter().any(|p| {
            (p.hardening_eff_pct - a.hardening_eff_pct).abs() < 0.05
                && (p.sputter_pct - a.sputter_pct).abs() < 0.02
        });
        if !dominated && !dup {
            front.push(a.clone());
        }
    }

    front.sort_by(|a, b| {
        b.hardening_eff_pct
            .partial_cmp(&a.hardening_eff_pct)
            .unwrap_or(Ordering::Equal)
    });

    while front.len() > max_points && front.len() > 2 {
        let n = front.len();
        let e_span = (front[0].hardening_eff_pct - front[n - 1].hardening_eff_pct)
            .abs()
            .max(1e-9);
        let s_span = (front[0].sputter_pct - front[n - 1].sputter_pct)
            .abs()
            .max(1e-9);
        let mut min_crowd = f64::INFINITY;
        let mut drop_idx = 1usize;
        for i in 1..(n - 1) {
            let de = (front[i - 1].hardening_eff_pct - front[i + 1].hardening_eff_pct).abs() / e_span;
            let ds = (front[i - 1].sputter_pct - front[i + 1].sputter_pct).abs() / s_span;
            if de + ds < min_crowd {
                min_crowd = de + ds;
                drop_idx = i;
            }
        }
        front.remove(drop_idx);
    }
    front
}

fn compute_sensitivity_audit(
    surr: &ClosedLoopSurrogate,
    bounds: &Bounds,
    opt: &SurrogateCandidate,
) -> Vec<SensitivityEntry> {
    let mut entries = Vec::with_capacity(DIM);
    let mut raw_energy = 0.0_f64;

    for d in 0..DIM {
        let span = bounds.span(d);
        let step = if d == 4 { 2.0 } else { 0.05 * span };
        let mut xp = opt.x;
        let mut xm = opt.x;
        xp[d] = (opt.x[d] + step).clamp(bounds.lo[d], bounds.hi[d]);
        xm[d] = (opt.x[d] - step).clamp(bounds.lo[d], bounds.hi[d]);
        let dx = (xp[d] - xm[d]).max(1e-12);

        let cp = surr.eval(&xp);
        let cm = surr.eval(&xm);
        let scale = (0.10 * span) / dx;
        let deff = (cp.hardening_eff_pct - cm.hardening_eff_pct) * scale;
        let dsput = (cp.sputter_pct - cm.sputter_pct) * scale;
        let mag_sq = deff * deff + (1.35 * dsput).powi(2);
        raw_energy += mag_sq;

        entries.push(SensitivityEntry {
            dim: d,
            name: PARAM_NAMES[d],
            unit: PARAM_UNITS[d],
            opt_val: if d == 4 { opt.x[d].round() } else { opt.x[d] },
            deff_norm: deff,
            dsput_norm: dsput,
            importance_pct: mag_sq,
        });
    }

    let denom = raw_energy.max(1e-18);
    for e in &mut entries {
        e.importance_pct = 100.0 * e.importance_pct / denom;
    }
    entries.sort_by(|a, b| {
        b.importance_pct
            .partial_cmp(&a.importance_pct)
            .unwrap_or(Ordering::Equal)
    });
    entries
}

#[derive(Clone, Debug)]
struct MdVerifiedRegime {
    name: String,
    angle_deg: f64,
    azimuth_deg: f64,
    voltage_kv: f64,
    temp_k: f64,
    bunch_size: usize,
    diffuse_pct: f64,
    trap_pct: f64,
    reflect_pct: f64,
    deviate_pct: f64,
    sputter_pct: f64,
    hardening_eff_pct: f64,
    surrogate_pred_eff_pct: f64,
    crn_compounds: usize,
    mean_depth_a: f64,
}

fn eval_real_md_point(
    base_cfg: &Config,
    pairs: &PairTable,
    snap_cache: &mut Vec<(f64, EquilibratedSnapshot)>,
    x: &[f64; DIM],
    n_ions: usize,
) -> (MdSample, crate::classifier::EnsembleSummary) {
    // Reuse equilibrated crystal snapshot if temperature is within 20 K (huge speedup!)
    let t_req = x[3];
    let snap = if let Some((_, s)) = snap_cache.iter().find(|(t, _)| (t - t_req).abs() < 20.0) {
        s.clone()
    } else {
        let mut rcfg = base_cfg.clone();
        rcfg.target_temp_k = t_req;
        rcfg.temp_clamp_k = (t_req + 200.0).max(500.0);
        let s = equilibrate_substrate(&rcfg, pairs);
        snap_cache.push((t_req, s.clone()));
        s
    };

    let mut rcfg = base_cfg.clone();
    rcfg.target_temp_k = t_req;
    rcfg.temp_clamp_k = (t_req + 200.0).max(500.0);
    let bunch = x[4].round().clamp(1.0, 40.0) as usize;
    let sum = run_ensemble(&rcfg, &snap, pairs, x[0], x[1], x[2], n_ions, Some(bunch));
    let crn_yield_pct = 100.0 * sum.crn_compounds as f64 / sum.total_ions.max(1) as f64;
    let sample = MdSample {
        x: *x,
        hardening_eff_pct: sum.hardening_efficiency_pct,
        sputter_pct: sum.sputter_pct,
        crn_yield_pct,
    };
    (sample, sum)
}

pub fn run_global_optimization(base_cfg: &Config) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = std::time::Instant::now();
    std::fs::create_dir_all(&base_cfg.out)?;
    let pairs = PairTable::new();
    let bounds = Bounds::standard();
    let mut snap_cache: Vec<(f64, EquilibratedSnapshot)> = Vec::new();

    // =========================================================================
    // PHASE 0: Real 1440-Atom MD Latin-Hypercube DoE for Closed-Loop RBF Fitting
    // =========================================================================
    println!(
        "=== Phase 0: Real 1440-Atom Many-Body EAM MD DoE ({} LHS points x {} ions) ===",
        base_cfg.opt_doe_points, base_cfg.opt_doe_ions
    );
    let mut rng_doe = Rng64::new(base_cfg.seed.wrapping_add(31_337));
    let doe_xs = latin_hypercube_init(base_cfg.opt_doe_points, &bounds, &mut rng_doe);
    let mut md_training: Vec<MdSample> = Vec::with_capacity(base_cfg.opt_doe_points + 6);

    for (k, x) in doe_xs.iter().enumerate() {
        let (sample, _) = eval_real_md_point(base_cfg, &pairs, &mut snap_cache, x, base_cfg.opt_doe_ions);
        println!(
            "  DoE [{:>2}/{}] angle={:>5.1} deg, azim={:>4.1}, V={:>4.1} kV, T={:>3.0} K, b={:>2} -> MD Eff={:>5.1}%, Sput={:>4.1}%, CrN={:>4.1}%",
            k + 1,
            doe_xs.len(),
            x[0],
            x[1],
            x[2],
            x[3],
            x[4].round() as usize,
            sample.hardening_eff_pct,
            sample.sputter_pct,
            sample.crn_yield_pct
        );
        md_training.push(sample);
    }

    // =========================================================================
    // PHASE 1: Fit Closed-Loop RBF Surrogate + Round 1 5D L-SHADE Exploration
    // =========================================================================
    println!("\n=== Phase 1: Closed-Loop Multiquadric RBF Fit & 5D L-SHADE Round 1 ===");
    let surr_r1 = ClosedLoopSurrogate::fit(&bounds, &md_training);
    let (best_r1, pareto_r1, _) = run_surrogate_lshade(&surr_r1, &bounds, 0x3316_4C4E_4954_0001);
    println!(
        "  Round 1 RBF Winner: angle={:.2} deg, azim={:.1} deg, V={:.2} kV, T={:.0} K, bunch={} -> Pred Eff={:.1}%, Sput={:.2}%",
        best_r1.x[0],
        best_r1.x[1],
        best_r1.x[2],
        best_r1.x[3],
        best_r1.x[4].round() as usize,
        best_r1.hardening_eff_pct,
        best_r1.sputter_pct
    );

    // =========================================================================
    // PHASE 2: Active Learning Infill (High-Stat 1440-Atom MD Verification)
    // =========================================================================
    println!(
        "\n=== Phase 2: Active Learning Infill & High-Stat 1440-Atom MD Verification ({} ions/regime) ===",
        base_cfg.opt_verify_ions
    );
    let low_sput_cand = pareto_r1
        .iter()
        .filter(|c| {
            let mut d2 = 0.0;
            for d in 0..DIM {
                let df = (c.x[d] - best_r1.x[d]) / bounds.span(d);
                d2 += df * df;
            }
            d2 > 1.0e-3
        })
        .min_by(|a, b| a.sputter_pct.partial_cmp(&b.sputter_pct).unwrap_or(Ordering::Equal))
        .cloned()
        .or_else(|| {
            pareto_r1
                .iter()
                .max_by(|a, b| {
                    a.hardening_eff_pct
                        .partial_cmp(&b.hardening_eff_pct)
                        .unwrap_or(Ordering::Equal)
                })
                .cloned()
        })
        .unwrap_or_else(|| best_r1.clone());

    let mut infill_specs: Vec<(&str, [f64; DIM])> = vec![
        ("lshade_rbf_optimum", best_r1.x),
        ("lshade_low_sputter", low_sput_cand.x),
        (
            "std_10kv_normal_001",
            [0.0, 0.0, base_cfg.voltage_kv, base_cfg.target_temp_k, base_cfg.bunch_size as f64],
        ),
        (
            "std_10kv_channel_101",
            [45.0, 0.0, base_cfg.voltage_kv, base_cfg.target_temp_k, base_cfg.bunch_size as f64],
        ),
        (
            "std_10kv_channel_111",
            [54.74, 45.0, base_cfg.voltage_kv, base_cfg.target_temp_k, base_cfg.bunch_size as f64],
        ),
    ];
    infill_specs.truncate(base_cfg.opt_verify_top.clamp(1, infill_specs.len()));

    let mut verified: Vec<MdVerifiedRegime> = Vec::with_capacity(infill_specs.len());
    let mut mae_eff_sum = 0.0_f64;
    for &(name, x) in &infill_specs {
        let pred = surr_r1.eval(&x);
        let (sample, s) =
            eval_real_md_point(base_cfg, &pairs, &mut snap_cache, &x, base_cfg.opt_verify_ions);
        let err = (s.hardening_efficiency_pct - pred.hardening_eff_pct).abs();
        mae_eff_sum += err;
        println!(
            "  VERIFIED [{:<20}] | Pred Eff={:>5.1}% vs MD Eff={:>5.1}% (|err|={:>4.1}%) | Sput={:>4.1}% | CrN={}",
            name,
            pred.hardening_eff_pct,
            s.hardening_efficiency_pct,
            err,
            s.sputter_pct,
            s.crn_compounds
        );
        md_training.push(sample);
        verified.push(MdVerifiedRegime {
            name: name.to_string(),
            angle_deg: x[0],
            azimuth_deg: x[1],
            voltage_kv: x[2],
            temp_k: x[3],
            bunch_size: x[4].round().clamp(1.0, 40.0) as usize,
            diffuse_pct: s.diffuse_pct,
            trap_pct: s.trap_pct,
            reflect_pct: s.reflect_pct,
            deviate_pct: s.deviate_pct,
            sputter_pct: s.sputter_pct,
            hardening_eff_pct: s.hardening_efficiency_pct,
            surrogate_pred_eff_pct: pred.hardening_eff_pct,
            crn_compounds: s.crn_compounds,
            mean_depth_a: s.mean_implanted_depth_a,
        });
    }
    let surrogate_mae_pct = mae_eff_sum / verified.len().max(1) as f64;

    // =========================================================================
    // PHASE 3: Closed-Loop RBF Refit (DoE + Infill) & Final Round 2 L-SHADE
    // =========================================================================
    println!(
        "\n=== Phase 3: Closed-Loop RBF Refit ({} real MD anchors, R1 MAE = {:.2}%) & Final 5D L-SHADE ===",
        md_training.len(),
        surrogate_mae_pct
    );
    let surr_final = ClosedLoopSurrogate::fit(&bounds, &md_training);
    let (best_final, pareto_final, history_final) =
        run_surrogate_lshade(&surr_final, &bounds, 0x3316_4C4E_4954_0002);
    let sensitivity = compute_sensitivity_audit(&surr_final, &bounds, &best_final);

    verified.sort_by(|a, b| {
        (b.hardening_eff_pct - 1.2 * b.sputter_pct)
            .partial_cmp(&(a.hardening_eff_pct - 1.2 * a.sputter_pct))
            .unwrap_or(Ordering::Equal)
    });

    // Write Pareto CSV
    {
        let mut f = BufWriter::new(File::create(format!(
            "{}/optimization_pareto.csv",
            base_cfg.out
        ))?);
        writeln!(
            f,
            "angle_deg,azimuth_deg,voltage_kv,temp_k,bunch_size,hardening_eff_pct,sputter_pct,crn_yield_pct,score"
        )?;
        for p in &pareto_final {
            writeln!(
                f,
                "{:.3},{:.2},{:.3},{:.1},{},{:.3},{:.3},{:.3},{:.3}",
                p.x[0],
                p.x[1],
                p.x[2],
                p.x[3],
                p.x[4].round() as usize,
                p.hardening_eff_pct,
                p.sputter_pct,
                p.crn_yield_pct,
                p.score
            )?;
        }
    }

    // Write L-SHADE Convergence CSV
    {
        let mut f = BufWriter::new(File::create(format!(
            "{}/optimization_convergence.csv",
            base_cfg.out
        ))?);
        writeln!(
            f,
            "generation,pop_size,best_eff_pct,best_sputter_pct,best_score,mean_f,mean_cr,pareto_pool_size"
        )?;
        for rec in &history_final {
            writeln!(
                f,
                "{},{},{:.3},{:.3},{:.3},{:.4},{:.4},{}",
                rec.generation,
                rec.pop_size,
                rec.best_eff_pct,
                rec.best_sputter_pct,
                rec.best_score,
                rec.mean_f,
                rec.mean_cr,
                rec.pareto_size
            )?;
        }
    }

    // Write 5D Sensitivity CSV
    {
        let mut f = BufWriter::new(File::create(format!(
            "{}/optimization_sensitivity.csv",
            base_cfg.out
        ))?);
        writeln!(
            f,
            "rank,dim_index,parameter,unit,opt_value,deff_per_10pct_span,dsput_per_10pct_span,importance_pct"
        )?;
        for (rank, s) in sensitivity.iter().enumerate() {
            writeln!(
                f,
                "{},{},{},{},{:.4},{:+.4},{:+.4},{:.2}",
                rank + 1,
                s.dim,
                s.name,
                s.unit,
                s.opt_val,
                s.deff_norm,
                s.dsput_norm,
                s.importance_pct
            )?;
        }
    }

    // Write MD Verified Regimes CSV
    {
        let mut f = BufWriter::new(File::create(format!(
            "{}/optimization_md.csv",
            base_cfg.out
        ))?);
        writeln!(
            f,
            "regime,angle_deg,azimuth_deg,voltage_kv,temp_k,bunch_size,diffuse_pct,trap_pct,reflect_pct,deviate_pct,sputter_pct,hardening_eff_pct,surrogate_pred_eff_pct,crn_compounds,mean_depth_a"
        )?;
        for d in &verified {
            writeln!(
                f,
                "{},{:.2},{:.2},{:.2},{:.1},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{:.3}",
                d.name,
                d.angle_deg,
                d.azimuth_deg,
                d.voltage_kv,
                d.temp_k,
                d.bunch_size,
                d.diffuse_pct,
                d.trap_pct,
                d.reflect_pct,
                d.deviate_pct,
                d.sputter_pct,
                d.hardening_eff_pct,
                d.surrogate_pred_eff_pct,
                d.crn_compounds,
                d.mean_depth_a
            )?;
        }
    }

    // Write Markdown Optimization Report
    {
        let mut md = BufWriter::new(File::create(format!(
            "{}/optimization_report.md",
            base_cfg.out
        ))?);
        writeln!(
            md,
            "# AISI 316L Plasma Nitriding v2.0 — Closed-Loop RBF + 5D L-SHADE Optimization Report\n"
        )?;
        writeln!(
            md,
            "- **Runtime:** {:.2} s | **Substrate:** {} atoms (`{}x{}x{}` FCC Many-Body EAM-ZBL)",
            t0.elapsed().as_secs_f64(),
            base_cfg.atom_count(),
            base_cfg.cells_x,
            base_cfg.cells_y,
            base_cfg.cells_z
        )?;
        writeln!(
            md,
            "- **Closed-Loop Surrogate:** Regularized Multiquadric RBF trained on **{} real MD evaluations** (Round 1 Surrogate-vs-MD MAE: **{:.2}%**)\n",
            md_training.len(),
            surrogate_mae_pct
        )?;

        writeln!(md, "## 1. 5D Parameter Sensitivity Ranking (Refitted Closed-Loop RBF Optimum)\n")?;
        writeln!(
            md,
            "| Rank | Parameter | Optimum | Unit | dEff / 10% span | dSputter / 10% span | Importance (%) |"
        )?;
        writeln!(md, "|---:|---|---:|---|---:|---:|---:|")?;
        for (i, s) in sensitivity.iter().enumerate() {
            writeln!(
                md,
                "| {} | `{}` | {:.3} | {} | {:+.2}% | {:+.2}% | {:.1}% |",
                i + 1,
                s.name,
                s.opt_val,
                s.unit,
                s.deff_norm,
                s.dsput_norm,
                s.importance_pct
            )?;
        }

        writeln!(md, "\n## 2. Active-Learning Infill & 1440-Atom MD Verified Operating Regimes\n")?;
        writeln!(
            md,
            "| Regime | Angle (deg) | Azim (deg) | Bias (kV) | Temp (K) | Bunch | RBF Pred Eff (%) | Real MD Eff (%) | Sputter (%) | CrN Bonds | Mean Depth (A) |"
        )?;
        writeln!(
            md,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )?;
        for d in &verified {
            writeln!(
                md,
                "| {} | {:.2} | {:.1} | {:.2} | {:.0} | {} | {:.1} | **{:.1}** | {:.1} | {} | {:.2} |",
                d.name,
                d.angle_deg,
                d.azimuth_deg,
                d.voltage_kv,
                d.temp_k,
                d.bunch_size,
                d.surrogate_pred_eff_pct,
                d.hardening_eff_pct,
                d.sputter_pct,
                d.crn_compounds,
                d.mean_depth_a
            )?;
        }
    }

    crate::plot::draw_all(&base_cfg.out)?;
    println!(
        "\nClosed-loop optimization complete in {:.2} s -> {}/optimization_report.md",
        t0.elapsed().as_secs_f64(),
        base_cfg.out
    );
    Ok(())
}

// =============================================================================
// DISTRIBUTED MAP-REDUCE CLOSED-LOOP OPTIMIZATION (16 DoE Runners + 5 Verify Runners)
// =============================================================================

fn collect_prefixed_csvs(
    dir: &std::path::Path,
    prefix: &str,
    out: &mut Vec<std::path::PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_dir() {
            collect_prefixed_csvs(&p, prefix, out)?;
        } else if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && name.starts_with(prefix)
            && name.ends_with(".csv")
        {
            out.push(p);
        }
    }
    Ok(())
}

/// Phase 0 Distributed Worker (`opt-doe-point --case-id K --opt-doe-points 16 --opt-doe-ions N --out DIR`):
/// Evaluates ONE deterministic Latin-Hypercube DoE point on a dedicated GitHub-hosted Runner.
pub fn run_opt_doe_point(base_cfg: &Config) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(&base_cfg.out)?;
    let pairs = PairTable::new();
    let bounds = Bounds::standard();
    let mut rng_doe = Rng64::new(base_cfg.seed.wrapping_add(31_337));
    let doe_xs = latin_hypercube_init(base_cfg.opt_doe_points, &bounds, &mut rng_doe);
    let x = doe_xs.get(base_cfg.case_id).ok_or_else(|| {
        format!(
            "invalid --case-id {} for opt-doe-point (expected 0..{})",
            base_cfg.case_id,
            doe_xs.len()
        )
    })?;

    let mut prod_cfg = base_cfg.clone();
    prod_cfg.cells_x = 6;
    prod_cfg.cells_y = 6;
    prod_cfg.cells_z = 10;
    let mut snap_cache = Vec::new();
    let (sample, _) = eval_real_md_point(&prod_cfg, &pairs, &mut snap_cache, x, prod_cfg.opt_doe_ions);
    println!(
        "  [Parallel DoE Runner {:02}/{}] angle={:>5.1} deg, azim={:>4.1}, V={:>4.1} kV, T={:>3.0} K, b={:>2} -> MD Eff={:>5.1}%, Sput={:>4.1}%, CrN={:>4.1}%",
        base_cfg.case_id + 1,
        doe_xs.len(),
        x[0],
        x[1],
        x[2],
        x[3],
        x[4].round() as usize,
        sample.hardening_eff_pct,
        sample.sputter_pct,
        sample.crn_yield_pct
    );

    let path = format!("{}/doe_{:02}.csv", base_cfg.out, base_cfg.case_id);
    let mut f = BufWriter::new(File::create(&path)?);
    writeln!(
        f,
        "case_id,angle_deg,azimuth_deg,voltage_kv,temp_k,bunch_size,hardening_eff_pct,sputter_pct,crn_yield_pct"
    )?;
    writeln!(
        f,
        "{},{:.6},{:.6},{:.6},{:.4},{:.4},{:.4},{:.4},{:.4}",
        base_cfg.case_id,
        sample.x[0],
        sample.x[1],
        sample.x[2],
        sample.x[3],
        sample.x[4],
        sample.hardening_eff_pct,
        sample.sputter_pct,
        sample.crn_yield_pct
    )?;
    Ok(())
}

fn parse_md_samples_from_csv(path: &std::path::Path) -> Result<Vec<(usize, MdSample)>, Box<dyn std::error::Error>> {
    let txt = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in txt.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let c: Vec<&str> = line.split(',').map(str::trim).collect();
        if c.len() < 9 {
            continue;
        }
        out.push((
            c[0].parse::<usize>()?,
            MdSample {
                x: [
                    c[1].parse()?,
                    c[2].parse()?,
                    c[3].parse()?,
                    c[4].parse()?,
                    c[5].parse()?,
                ],
                hardening_eff_pct: c[6].parse()?,
                sputter_pct: c[7].parse()?,
                crn_yield_pct: c[8].parse()?,
            },
        ));
    }
    Ok(out)
}

/// Phase 1 Reducer (`opt-r1 --in-dir DOE_DIR --out R1_DIR`):
/// Loads all parallel `doe_*.csv`, fits Round 1 Multiquadric RBF, runs Round 1 5D L-SHADE,
/// and writes `doe_merged.csv` + `infill_plan.csv` for the 5 parallel verification runners.
pub fn run_opt_round1(base_cfg: &Config) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(&base_cfg.out)?;
    let bounds = Bounds::standard();
    let mut files = Vec::new();
    collect_prefixed_csvs(std::path::Path::new(&base_cfg.in_dir), "doe_", &mut files)?;
    files.sort();
    if files.is_empty() {
        return Err(format!("no doe_*.csv found under '{}'", base_cfg.in_dir).into());
    }

    let mut by_id = std::collections::BTreeMap::new();
    for fp in &files {
        for (cid, s) in parse_md_samples_from_csv(fp)? {
            by_id.insert(cid, s);
        }
    }
    let md_training: Vec<MdSample> = by_id.values().cloned().collect();
    println!(
        "=== Phase 1 (Distributed): Fitting Round 1 RBF on {} Parallel DoE MD Anchors ===",
        md_training.len()
    );

    // Save unified doe_merged.csv
    {
        let mut f = BufWriter::new(File::create(format!("{}/doe_merged.csv", base_cfg.out))?);
        writeln!(
            f,
            "case_id,angle_deg,azimuth_deg,voltage_kv,temp_k,bunch_size,hardening_eff_pct,sputter_pct,crn_yield_pct"
        )?;
        for (cid, s) in &by_id {
            writeln!(
                f,
                "{},{:.6},{:.6},{:.6},{:.4},{:.4},{:.4},{:.4},{:.4}",
                cid, s.x[0], s.x[1], s.x[2], s.x[3], s.x[4], s.hardening_eff_pct, s.sputter_pct, s.crn_yield_pct
            )?;
        }
    }

    let surr_r1 = ClosedLoopSurrogate::fit(&bounds, &md_training);
    let (best_r1, pareto_r1, _) = run_surrogate_lshade(&surr_r1, &bounds, 0x3316_4C4E_4954_0001);
    let low_sput_cand = pareto_r1
        .iter()
        .filter(|c| {
            let mut d2 = 0.0;
            for d in 0..DIM {
                let df = (c.x[d] - best_r1.x[d]) / bounds.span(d);
                d2 += df * df;
            }
            d2 > 1.0e-3
        })
        .min_by(|a, b| a.sputter_pct.partial_cmp(&b.sputter_pct).unwrap_or(Ordering::Equal))
        .cloned()
        .or_else(|| {
            pareto_r1
                .iter()
                .max_by(|a, b| {
                    a.hardening_eff_pct
                        .partial_cmp(&b.hardening_eff_pct)
                        .unwrap_or(Ordering::Equal)
                })
                .cloned()
        })
        .unwrap_or_else(|| best_r1.clone());

    let mut infill_specs: Vec<(&str, [f64; DIM])> = vec![
        ("lshade_rbf_optimum", best_r1.x),
        ("lshade_low_sputter", low_sput_cand.x),
        (
            "std_10kv_normal_001",
            [0.0, 0.0, base_cfg.voltage_kv, base_cfg.target_temp_k, base_cfg.bunch_size as f64],
        ),
        (
            "std_10kv_channel_101",
            [45.0, 0.0, base_cfg.voltage_kv, base_cfg.target_temp_k, base_cfg.bunch_size as f64],
        ),
        (
            "std_10kv_channel_111",
            [54.74, 45.0, base_cfg.voltage_kv, base_cfg.target_temp_k, base_cfg.bunch_size as f64],
        ),
    ];
    infill_specs.truncate(base_cfg.opt_verify_top.clamp(1, infill_specs.len()));

    let mut pf = BufWriter::new(File::create(format!("{}/infill_plan.csv", base_cfg.out))?);
    writeln!(
        pf,
        "case_id,regime,angle_deg,azimuth_deg,voltage_kv,temp_k,bunch_size,pred_eff_pct"
    )?;
    for (idx, &(name, x)) in infill_specs.iter().enumerate() {
        let pred = surr_r1.eval(&x);
        writeln!(
            pf,
            "{},{},{:.6},{:.6},{:.6},{:.4},{:.4},{:.4}",
            idx, name, x[0], x[1], x[2], x[3], x[4], pred.hardening_eff_pct
        )?;
        println!(
            "  Infill [{idx}] {:<20} | angle={:>5.2} deg, V={:>4.2} kV, T={:>3.0} K -> RBF Pred Eff={:>5.1}%",
            name, x[0], x[2], x[3], pred.hardening_eff_pct
        );
    }
    Ok(())
}

/// Phase 2 Distributed Worker (`opt-verify-case --in-dir R1_DIR --case-id K --opt-verify-ions N --out DIR`):
/// Evaluates ONE active-learning infill regime in high-stat 1440-atom MD on a dedicated Runner.
pub fn run_opt_verify_case(base_cfg: &Config) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(&base_cfg.out)?;
    let plan_path = format!("{}/infill_plan.csv", base_cfg.in_dir);
    let txt = std::fs::read_to_string(&plan_path)?;
    let mut chosen: Option<(String, [f64; DIM], f64)> = None;
    for line in txt.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let c: Vec<&str> = line.split(',').map(str::trim).collect();
        if c.len() < 8 {
            continue;
        }
        if c[0].parse::<usize>()? == base_cfg.case_id {
            chosen = Some((
                c[1].to_string(),
                [
                    c[2].parse()?,
                    c[3].parse()?,
                    c[4].parse()?,
                    c[5].parse()?,
                    c[6].parse()?,
                ],
                c[7].parse()?,
            ));
            break;
        }
    }
    let Some((name, x, pred_eff)) = chosen else {
        println!(
            "  [Verify Runner {}] No matching row in infill_plan.csv (skipped cleanly).",
            base_cfg.case_id
        );
        return Ok(());
    };

    let pairs = PairTable::new();
    let mut prod_cfg = base_cfg.clone();
    prod_cfg.cells_x = 6;
    prod_cfg.cells_y = 6;
    prod_cfg.cells_z = 10;
    let mut snap_cache = Vec::new();
    let (sample, s) = eval_real_md_point(&prod_cfg, &pairs, &mut snap_cache, &x, prod_cfg.opt_verify_ions);
    println!(
        "  [Parallel Verify Runner {}] {:<20} | Pred={:>5.1}% vs MD={:>5.1}% | Sput={:>4.1}% | CrN={}",
        base_cfg.case_id, name, pred_eff, s.hardening_efficiency_pct, s.sputter_pct, s.crn_compounds
    );

    let out_path = format!("{}/verify_{:02}.csv", base_cfg.out, base_cfg.case_id);
    let mut f = BufWriter::new(File::create(&out_path)?);
    writeln!(
        f,
        "case_id,regime,angle_deg,azimuth_deg,voltage_kv,temp_k,bunch_size,diffuse_pct,trap_pct,reflect_pct,deviate_pct,sputter_pct,hardening_eff_pct,surrogate_pred_eff_pct,crn_compounds,crn_yield_pct,mean_depth_a"
    )?;
    writeln!(
        f,
        "{},{},{:.6},{:.6},{:.6},{:.4},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{:.4},{:.4}",
        base_cfg.case_id,
        name,
        x[0],
        x[1],
        x[2],
        x[3],
        x[4].round().clamp(1.0, 40.0) as usize,
        s.diffuse_pct,
        s.trap_pct,
        s.reflect_pct,
        s.deviate_pct,
        s.sputter_pct,
        s.hardening_efficiency_pct,
        pred_eff,
        s.crn_compounds,
        sample.crn_yield_pct,
        s.mean_implanted_depth_a
    )?;
    Ok(())
}

/// Phase 3 Finalizer (`opt-finalize --in-dir MERGED_DIR --out OUT`):
/// Combines `doe_merged.csv` + all `verify_*.csv`, refits closed-loop RBF, runs Round 2 L-SHADE
/// + Pareto + 5D Sensitivity, writes all 4 optimization CSVs + Markdown report + Q1 Figs 6 & 7.
pub fn run_opt_finalize(base_cfg: &Config) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = std::time::Instant::now();
    std::fs::create_dir_all(&base_cfg.out)?;
    let bounds = Bounds::standard();

    // Load doe_merged.csv (or doe_*.csv fallback)
    let mut doe_files = Vec::new();
    collect_prefixed_csvs(std::path::Path::new(&base_cfg.in_dir), "doe_", &mut doe_files)?;
    doe_files.sort();
    let mut doe_by_id = std::collections::BTreeMap::new();
    for fp in &doe_files {
        for (cid, s) in parse_md_samples_from_csv(fp)? {
            doe_by_id.insert(cid, s);
        }
    }
    let mut md_training: Vec<MdSample> = doe_by_id.into_values().collect();
    if md_training.is_empty() {
        return Err(format!("no DoE MD anchors found under '{}'", base_cfg.in_dir).into());
    }

    // Load all verify_*.csv from parallel Phase 2 runners
    let mut ver_files = Vec::new();
    collect_prefixed_csvs(std::path::Path::new(&base_cfg.in_dir), "verify_", &mut ver_files)?;
    ver_files.sort();
    let mut verified: Vec<MdVerifiedRegime> = Vec::new();
    let mut mae_sum = 0.0_f64;

    for fp in &ver_files {
        let txt = std::fs::read_to_string(fp)?;
        for line in txt.lines().skip(1) {
            if line.trim().is_empty() {
                continue;
            }
            let c: Vec<&str> = line.split(',').map(str::trim).collect();
            if c.len() < 17 {
                continue;
            }
            let angle: f64 = c[2].parse()?;
            let azim: f64 = c[3].parse()?;
            let volt: f64 = c[4].parse()?;
            let temp: f64 = c[5].parse()?;
            let bunch: usize = c[6].parse()?;
            let diff_p: f64 = c[7].parse()?;
            let trap_p: f64 = c[8].parse()?;
            let refl_p: f64 = c[9].parse()?;
            let dev_p: f64 = c[10].parse()?;
            let sput_p: f64 = c[11].parse()?;
            let eff_p: f64 = c[12].parse()?;
            let pred_p: f64 = c[13].parse()?;
            let crn_cnt: usize = c[14].parse()?;
            let crn_y: f64 = c[15].parse()?;
            let depth_a: f64 = c[16].parse()?;

            mae_sum += (eff_p - pred_p).abs();
            md_training.push(MdSample {
                x: [angle, azim, volt, temp, bunch as f64],
                hardening_eff_pct: eff_p,
                sputter_pct: sput_p,
                crn_yield_pct: crn_y,
            });
            verified.push(MdVerifiedRegime {
                name: c[1].to_string(),
                angle_deg: angle,
                azimuth_deg: azim,
                voltage_kv: volt,
                temp_k: temp,
                bunch_size: bunch,
                diffuse_pct: diff_p,
                trap_pct: trap_p,
                reflect_pct: refl_p,
                deviate_pct: dev_p,
                sputter_pct: sput_p,
                hardening_eff_pct: eff_p,
                surrogate_pred_eff_pct: pred_p,
                crn_compounds: crn_cnt,
                mean_depth_a: depth_a,
            });
        }
    }
    let surrogate_mae_pct = mae_sum / verified.len().max(1) as f64;

    println!(
        "=== Phase 3 (Distributed Finalize): Closed-Loop RBF Refit ({} real MD anchors, R1 MAE = {:.2}%) ===",
        md_training.len(),
        surrogate_mae_pct
    );
    let surr_final = ClosedLoopSurrogate::fit(&bounds, &md_training);
    let (best_final, pareto_final, history_final) =
        run_surrogate_lshade(&surr_final, &bounds, 0x3316_4C4E_4954_0002);
    let sensitivity = compute_sensitivity_audit(&surr_final, &bounds, &best_final);

    verified.sort_by(|a, b| {
        (b.hardening_eff_pct - 1.2 * b.sputter_pct)
            .partial_cmp(&(a.hardening_eff_pct - 1.2 * a.sputter_pct))
            .unwrap_or(Ordering::Equal)
    });

    // Write identical 4 CSVs + Markdown Report + Q1 Figures 6 & 7
    {
        let mut f = BufWriter::new(File::create(format!("{}/optimization_pareto.csv", base_cfg.out))?);
        writeln!(f, "angle_deg,azimuth_deg,voltage_kv,temp_k,bunch_size,hardening_eff_pct,sputter_pct,crn_yield_pct,score")?;
        for p in &pareto_final {
            writeln!(
                f,
                "{:.3},{:.2},{:.3},{:.1},{},{:.3},{:.3},{:.3},{:.3}",
                p.x[0], p.x[1], p.x[2], p.x[3], p.x[4].round() as usize, p.hardening_eff_pct, p.sputter_pct, p.crn_yield_pct, p.score
            )?;
        }
    }
    {
        let mut f = BufWriter::new(File::create(format!("{}/optimization_convergence.csv", base_cfg.out))?);
        writeln!(f, "generation,pop_size,best_eff_pct,best_sputter_pct,best_score,mean_f,mean_cr,pareto_pool_size")?;
        for rec in &history_final {
            writeln!(
                f,
                "{},{},{:.3},{:.3},{:.3},{:.4},{:.4},{}",
                rec.generation, rec.pop_size, rec.best_eff_pct, rec.best_sputter_pct, rec.best_score, rec.mean_f, rec.mean_cr, rec.pareto_size
            )?;
        }
    }
    {
        let mut f = BufWriter::new(File::create(format!("{}/optimization_sensitivity.csv", base_cfg.out))?);
        writeln!(f, "rank,dim_index,parameter,unit,opt_value,deff_per_10pct_span,dsput_per_10pct_span,importance_pct")?;
        for (rank, s) in sensitivity.iter().enumerate() {
            writeln!(
                f,
                "{},{},{},{},{:.4},{:+.4},{:+.4},{:.2}",
                rank + 1, s.dim, s.name, s.unit, s.opt_val, s.deff_norm, s.dsput_norm, s.importance_pct
            )?;
        }
    }
    {
        let mut f = BufWriter::new(File::create(format!("{}/optimization_md.csv", base_cfg.out))?);
        writeln!(f, "regime,angle_deg,azimuth_deg,voltage_kv,temp_k,bunch_size,diffuse_pct,trap_pct,reflect_pct,deviate_pct,sputter_pct,hardening_eff_pct,surrogate_pred_eff_pct,crn_compounds,mean_depth_a")?;
        for d in &verified {
            writeln!(
                f,
                "{},{:.2},{:.2},{:.2},{:.1},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{:.3}",
                d.name, d.angle_deg, d.azimuth_deg, d.voltage_kv, d.temp_k, d.bunch_size,
                d.diffuse_pct, d.trap_pct, d.reflect_pct, d.deviate_pct, d.sputter_pct,
                d.hardening_eff_pct, d.surrogate_pred_eff_pct, d.crn_compounds, d.mean_depth_a
            )?;
        }
    }
    {
        let mut md = BufWriter::new(File::create(format!("{}/optimization_report.md", base_cfg.out))?);
        writeln!(md, "# AISI 316L Plasma Nitriding v3.2 — Distributed Closed-Loop RBF + 5D L-SHADE Optimization Report\n")?;
        writeln!(
            md,
            "- **Finalize Runtime:** {:.2} s | **Substrate:** 1440 atoms (`6x6x10` FCC Many-Body EAM-ZBL)",
            t0.elapsed().as_secs_f64()
        )?;
        writeln!(
            md,
            "- **Closed-Loop Surrogate:** Regularized Multiquadric RBF trained on **{} real parallel MD evaluations** (Round 1 Surrogate-vs-MD MAE: **{:.2}%**)\n",
            md_training.len(),
            surrogate_mae_pct
        )?;
        writeln!(md, "## 1. 5D Parameter Sensitivity Ranking (Refitted Closed-Loop RBF Optimum)\n")?;
        writeln!(md, "| Rank | Parameter | Optimum | Unit | dEff / 10% span | dSputter / 10% span | Importance (%) |")?;
        writeln!(md, "|---:|---|---:|---|---:|---:|---:|")?;
        for (i, s) in sensitivity.iter().enumerate() {
            writeln!(
                md,
                "| {} | `{}` | {:.3} | {} | {:+.2}% | {:+.2}% | {:.1}% |",
                i + 1, s.name, s.opt_val, s.unit, s.deff_norm, s.dsput_norm, s.importance_pct
            )?;
        }
        writeln!(md, "\n## 2. Active-Learning Infill & 1440-Atom MD Verified Operating Regimes\n")?;
        writeln!(md, "| Regime | Angle (deg) | Azim (deg) | Bias (kV) | Temp (K) | Bunch | RBF Pred Eff (%) | Real MD Eff (%) | Sputter (%) | CrN Bonds | Mean Depth (A) |")?;
        writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")?;
        for d in &verified {
            writeln!(
                md,
                "| {} | {:.2} | {:.1} | {:.2} | {:.0} | {} | {:.1} | **{:.1}** | {:.1} | {} | {:.2} |",
                d.name, d.angle_deg, d.azimuth_deg, d.voltage_kv, d.temp_k, d.bunch_size,
                d.surrogate_pred_eff_pct, d.hardening_eff_pct, d.sputter_pct, d.crn_compounds, d.mean_depth_a
            )?;
        }
    }

    crate::plot::draw_all(&base_cfg.out)?;
    println!("Distributed closed-loop optimization finalized -> {}/optimization_report.md", base_cfg.out);
    Ok(())
}
