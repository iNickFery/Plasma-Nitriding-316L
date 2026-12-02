//! Q1 / ISI Journal-Grade Publication Figures (300-DPI HD PNG + Lossless Vector SVG)
//! using `plotters` with Okabe-Ito/Nature colorblind-safe palette, zero `fontconfig` dependency
//! (`ab_glyph` auto font loader), panel labels (a)-(c), residual diagnostics, depth profile,
//! Arrhenius law, Pareto frontier, and 5D L-SHADE convergence & sensitivity audit.

use crate::physics::arrhenius_diffusivity_cm2_s;
use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};
use plotters::style::{FontStyle, register_font};
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

type Res<T = ()> = Result<T, Box<dyn std::error::Error>>;

const NAVY: RGBColor = RGBColor(18, 66, 126);
const VERMILION: RGBColor = RGBColor(213, 62, 24);
const TEAL: RGBColor = RGBColor(0, 148, 115);
const ROYAL: RGBColor = RGBColor(124, 58, 202);
const AMBER: RGBColor = RGBColor(225, 138, 0);
const SLATE: RGBColor = RGBColor(82, 96, 118);
const INK: RGBColor = RGBColor(24, 30, 42);
const GRID_MAJOR: RGBColor = RGBColor(216, 223, 233);
const GRID_MINOR: RGBColor = RGBColor(238, 242, 248);
const BADGE_BG: RGBColor = RGBColor(248, 250, 253);
const BADGE_BORDER: RGBColor = RGBColor(175, 188, 206);

struct Table {
    cols: HashMap<String, Vec<f64>>,
    str_cols: HashMap<String, Vec<String>>,
}

impl Table {
    fn read(path: &str) -> Res<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut lines = text.lines();
        let head: Vec<String> = lines
            .next()
            .ok_or("empty CSV")?
            .split(',')
            .map(|s| s.trim().to_string())
            .collect();
        let mut f_cols = vec![Vec::new(); head.len()];
        let mut s_cols = vec![Vec::new(); head.len()];
        for l in lines {
            if l.trim().is_empty() {
                continue;
            }
            for (k, v) in l.split(',').enumerate() {
                if k < head.len() {
                    let t = v.trim();
                    s_cols[k].push(t.to_string());
                    f_cols[k].push(t.parse::<f64>().unwrap_or(f64::NAN));
                }
            }
        }
        Ok(Self {
            cols: head.iter().cloned().zip(f_cols).collect(),
            str_cols: head.into_iter().zip(s_cols).collect(),
        })
    }

    fn col(&self, name: &str) -> &[f64] {
        self.cols.get(name).map(Vec::as_slice).unwrap_or(&[])
    }

    fn scol(&self, name: &str) -> &[String] {
        self.str_cols.get(name).map(Vec::as_slice).unwrap_or(&[])
    }
}

const EMBEDDED_DEJAVU: &[u8] = include_bytes!("../assets/DejaVuSans.ttf");
static FONT_LOADED: OnceLock<bool> = OnceLock::new();

pub fn ensure_font() -> Res {
    let loaded = *FONT_LOADED.get_or_init(|| {
        let ok_norm = register_font("sans-serif", FontStyle::Normal, EMBEDDED_DEJAVU).is_ok();
        let _ = register_font("sans-serif", FontStyle::Bold, EMBEDDED_DEJAVU);
        ok_norm
    });
    if !loaded {
        eprintln!("warning: failed to register embedded DejaVuSans.ttf");
    }
    Ok(())
}

fn draw_banner<DB: DrawingBackend>(
    area: &DrawingArea<DB, Shift>,
    title: &str,
    subtitle: &str,
) -> Res
where
    DB::ErrorType: 'static,
{
    area.fill(&WHITE)?;
    let (w, h) = area.dim_in_pixel();
    area.draw(&Text::new(
        title.to_string(),
        (36, 18),
        TextStyle::from(("sans-serif", 30).into_font().style(FontStyle::Bold))
            .color(&INK)
            .pos(Pos::new(HPos::Left, VPos::Top)),
    ))?;
    area.draw(&Text::new(
        subtitle.to_string(),
        (36, 56),
        TextStyle::from(("sans-serif", 19).into_font())
            .color(&SLATE)
            .pos(Pos::new(HPos::Left, VPos::Top)),
    ))?;
    area.draw(&PathElement::new(
        vec![(36, h as i32 - 4), (w as i32 - 36, h as i32 - 4)],
        GRID_MAJOR.stroke_width(2),
    ))?;
    Ok(())
}

fn draw_shaded_area<DB: DrawingBackend>(
    chart: &mut ChartContext<
        DB,
        Cartesian2d<plotters::coord::types::RangedCoordf64, plotters::coord::types::RangedCoordf64>,
    >,
    pts: &[(f64, f64)],
    baseline: f64,
    style: ShapeStyle,
) -> Res
where
    DB::ErrorType: 'static,
{
    let clean: Vec<(f64, f64)> = pts
        .iter()
        .copied()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .collect();
    if clean.len() < 2 {
        return Ok(());
    }
    let mut poly = Vec::with_capacity(clean.len() + 2);
    poly.push((clean[0].0, baseline));
    poly.extend_from_slice(&clean);
    poly.push((clean[clean.len() - 1].0, baseline));
    chart.draw_series(std::iter::once(Polygon::new(poly, style)))?;
    Ok(())
}

fn draw_dashed_segment<DB: DrawingBackend>(
    chart: &mut ChartContext<
        DB,
        Cartesian2d<plotters::coord::types::RangedCoordf64, plotters::coord::types::RangedCoordf64>,
    >,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    n_dashes: usize,
    style: ShapeStyle,
) -> Res
where
    DB::ErrorType: 'static,
{
    let nd = n_dashes.max(2);
    for k in 0..nd {
        let t0 = k as f64 / nd as f64;
        let t1 = (k as f64 + 0.58) / nd as f64;
        let ax = x0 + (x1 - x0) * t0;
        let ay = y0 + (y1 - y0) * t0;
        let bx = x0 + (x1 - x0) * t1.min(1.0);
        let by = y0 + (y1 - y0) * t1.min(1.0);
        chart.draw_series(std::iter::once(PathElement::new(vec![(ax, ay), (bx, by)], style)))?;
    }
    Ok(())
}

fn draw_info_badge<DB: DrawingBackend>(
    area: &DrawingArea<DB, Shift>,
    x_px: i32,
    y_px: i32,
    w_px: i32,
    lines: &[String],
) -> Res
where
    DB::ErrorType: 'static,
{
    let line_h = 24;
    let h_px = (lines.len() as i32) * line_h + 18;
    area.draw(&Rectangle::new(
        [(x_px, y_px), (x_px + w_px, y_px + h_px)],
        BADGE_BG.filled(),
    ))?;
    area.draw(&Rectangle::new(
        [(x_px, y_px), (x_px + w_px, y_px + h_px)],
        BADGE_BORDER.stroke_width(2),
    ))?;
    for (idx, line) in lines.iter().enumerate() {
        let is_head = idx == 0;
        let font = if is_head {
            ("sans-serif", 18).into_font().style(FontStyle::Bold)
        } else {
            ("sans-serif", 17).into_font()
        };
        area.draw(&Text::new(
            line.clone(),
            (x_px + 12, y_px + 10 + (idx as i32) * line_h),
            TextStyle::from(font)
                .color(if is_head { &NAVY } else { &INK })
                .pos(Pos::new(HPos::Left, VPos::Top)),
        ))?;
    }
    Ok(())
}

fn render_dual<F1, F2>(dir: &str, stem: &str, w: u32, h: u32, draw_png: F1, draw_svg: F2) -> Res
where
    F1: FnOnce(DrawingArea<BitMapBackend, Shift>) -> Res,
    F2: FnOnce(DrawingArea<SVGBackend, Shift>) -> Res,
{
    draw_png(BitMapBackend::new(&format!("{dir}/{stem}.png"), (w, h)).into_drawing_area())?;
    draw_svg(SVGBackend::new(&format!("{dir}/{stem}.svg"), (w, h)).into_drawing_area())?;
    println!("  Publication figure: {dir}/{stem}.{{png,svg}} ({w}x{h})");
    Ok(())
}

pub fn draw_all(dir: &str) -> Res {
    ensure_font()?;

    if Path::new(&format!("{dir}/single_ion_timeseries.csv")).exists()
        || Path::new(&format!("{dir}/ensemble_10k_timeseries.csv")).exists()
    {
        draw_fig1_phenomena_timeseries(dir)?;
    }
    if Path::new(&format!("{dir}/single_ion_timeseries.csv")).exists() {
        draw_fig2_single_ion_dynamics(dir)?;
    }
    if Path::new(&format!("{dir}/ensemble_probabilities.csv")).exists() {
        draw_fig3_probabilities_and_bonds(dir)?;
    }
    if Path::new(&format!("{dir}/angle_sweep.csv")).exists() {
        draw_fig4_angle_optimization(dir)?;
    }
    if Path::new(&format!("{dir}/depth_profile.csv")).exists() {
        draw_fig5_depth_and_arrhenius(dir)?;
    }
    if Path::new(&format!("{dir}/optimization_pareto.csv")).exists()
        || Path::new(&format!("{dir}/optimization_md.csv")).exists()
    {
        draw_fig6_optimization_pareto(dir)?;
    }
    if Path::new(&format!("{dir}/optimization_convergence.csv")).exists()
        || Path::new(&format!("{dir}/optimization_sensitivity.csv")).exists()
    {
        draw_fig7_lshade_convergence_sensitivity(dir)?;
    }
    if Path::new(&format!("{dir}/dose_evolution.csv")).exists() {
        draw_fig8_cumulative_dose(dir)?;
    }
    Ok(())
}

// =============================================================================
// FIGURE 1: 2-Panel Time Evolution of 5 Interaction Phenomena (1 Ion vs 10k Ions)
// =============================================================================
fn draw_fig1_phenomena_timeseries(dir: &str) -> Res {
    let s1 = Table::read(&format!("{dir}/single_ion_timeseries.csv")).ok();
    let s10k = Table::read(&format!("{dir}/ensemble_10k_timeseries.csv")).ok();

    fn draw_panel<DB: DrawingBackend>(
        area: &DrawingArea<DB, Shift>,
        tbl: &Table,
        caption: &str,
    ) -> Res
    where
        DB::ErrorType: 'static,
    {
        let t = tbl.col("time_fs");
        let diff = tbl.col("diffuse_pct");
        let trap = tbl.col("trap_pct");
        let refl = tbl.col("reflect_pct");
        let dev = tbl.col("deviate_pct");
        let sput = tbl.col("sputter_pct");
        let tmax = t.last().copied().unwrap_or(300.0).max(1.0);

        let mut c = ChartBuilder::on(area)
            .caption(
                caption,
                ("sans-serif", 24).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(56)
            .y_label_area_size(86)
            .build_cartesian_2d(0.0..tmax, 0.0_f64..105.0_f64)?;

        c.configure_mesh()
            .x_desc("Time t (fs)")
            .y_desc("Ion Outcome Fraction (%)")
            .x_labels(9)
            .y_labels(6)
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 19).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 21).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        let series: [(&str, &[f64], RGBColor); 5] = [
            ("Diffuse (Implanted/Bulk)", diff, NAVY),
            ("Trap (Nitride/Interstitial)", trap, TEAL),
            ("Reflect (Backscattered)", refl, VERMILION),
            ("Deviate (Coulomb/Grazing)", dev, AMBER),
            ("Sputter (Metal Ejection)", sput, ROYAL),
        ];

        for (lbl, ys, col) in series {
            c.draw_series(LineSeries::new(
                t.iter().copied().zip(ys.iter().copied()),
                col.stroke_width(3),
            ))?
            .label(lbl)
            .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], col.stroke_width(3)));
        }

        c.configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .margin(14)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 17).into_font().color(&INK))
            .draw()?;
        Ok(())
    }

    fn render<DB: DrawingBackend>(
        root: DrawingArea<DB, Shift>,
        s1: Option<&Table>,
        s10k: Option<&Table>,
    ) -> Res
    where
        DB::ErrorType: 'static,
    {
        root.fill(&WHITE)?;
        let (banner, body) = root.split_vertically(96);
        draw_banner(
            &banner,
            "Fig. 1 | Time Evolution of 5 Plasma-Surface Interaction Phenomena (1440-Atom 316L)",
            "Comparison between Single N+ Ion trajectory and 10,000-Ion Parallel Plasma Micro-Bunch Ensemble",
        )?;
        let (top, bot) = body.split_vertically(660);
        if let Some(t1) = s1 {
            draw_panel(&top, t1, "(a) Single N+ Ion State Evolution vs. Time")?;
        }
        if let Some(t2) = s10k {
            draw_panel(&bot, t2, "(b) 10,000-Ion Ensemble Outcome Evolution vs. Time")?;
        }
        root.present()?;
        Ok(())
    }

    render_dual(
        dir,
        "1_phenomena_timeseries",
        2200,
        1420,
        |r| render(r, s1.as_ref(), s10k.as_ref()),
        |r| render(r, s1.as_ref(), s10k.as_ref()),
    )
}

// =============================================================================
// FIGURE 2: 3-Panel Single-Ion Depth, Kinetic Energy & Thermostat Regulation
// =============================================================================
fn draw_fig2_single_ion_dynamics(dir: &str) -> Res {
    let tbl = Table::read(&format!("{dir}/single_ion_timeseries.csv"))?;
    let t = tbl.col("time_fs");
    let depth = tbl.col("avg_ion_depth_a");
    let energy = tbl.col("avg_ion_energy_ev");
    let temp = tbl.col("avg_temp_k");
    if t.is_empty() {
        return Ok(());
    }

    fn render<DB: DrawingBackend>(
        root: DrawingArea<DB, Shift>,
        t: &[f64],
        depth: &[f64],
        energy: &[f64],
        temp: &[f64],
    ) -> Res
    where
        DB::ErrorType: 'static,
    {
        root.fill(&WHITE)?;
        let (banner, body) = root.split_vertically(96);
        draw_banner(
            &banner,
            "Fig. 2 | Single N+ Ion Implantation Kinematics & Laboratory Thermostat Audit",
            "Penetration depth z(t), Lindhard-Scharff + nuclear energy loss E(t), and 300 K / 500 K thermal control",
        )?;

        let (p1, rest) = body.split_vertically(480);
        let (p2, p3) = rest.split_vertically(480);
        let tmax = t.last().copied().unwrap_or(300.0).max(1.0);

        // Panel (a): Depth
        let dmin = depth.iter().copied().fold(f64::INFINITY, f64::min).min(-6.0);
        let dmax = depth.iter().copied().fold(f64::NEG_INFINITY, f64::max).max(12.0) + 2.0;
        let mut c1 = ChartBuilder::on(&p1)
            .caption(
                "(a) N+ Ion Penetration Depth Below (001) Surface",
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(20)
            .x_label_area_size(46)
            .y_label_area_size(90)
            .build_cartesian_2d(0.0..tmax, dmin..dmax)?;
        c1.configure_mesh()
            .x_desc("Time t (fs)")
            .y_desc("Depth z (A)")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;
        draw_dashed_segment(&mut c1, 0.0, 0.0, tmax, 0.0, 40, SLATE.stroke_width(2))?;
        let dpts: Vec<(f64, f64)> = t.iter().copied().zip(depth.iter().copied()).collect();
        draw_shaded_area(&mut c1, &dpts, 0.0, NAVY.mix(0.14).filled())?;
        c1.draw_series(LineSeries::new(dpts, NAVY.stroke_width(3)))?;

        // Panel (b): Ion Kinetic Energy
        let emax = energy.iter().copied().fold(100.0_f64, f64::max) * 1.12;
        let mut c2 = ChartBuilder::on(&p2)
            .caption(
                "(b) Ion Kinetic Energy Dissipation (Nuclear ZBL + Electronic Stopping)",
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(20)
            .x_label_area_size(46)
            .y_label_area_size(90)
            .build_cartesian_2d(0.0..tmax, 0.0..emax)?;
        c2.configure_mesh()
            .x_desc("Time t (fs)")
            .y_desc("Kinetic Energy (eV)")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;
        let epts: Vec<(f64, f64)> = t.iter().copied().zip(energy.iter().copied()).collect();
        draw_shaded_area(&mut c2, &epts, 0.0, AMBER.mix(0.18).filled())?;
        c2.draw_series(LineSeries::new(epts, AMBER.stroke_width(3)))?;

        // Panel (c): Substrate Temperature & Thermostat bounds
        let t_hi = temp.iter().copied().fold(520.0_f64, f64::max) + 25.0;
        let mut c3 = ChartBuilder::on(&p3)
            .caption(
                "(c) 1440-Atom Crystal Temperature & Rear-Fan Thermostat Control",
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(20)
            .x_label_area_size(52)
            .y_label_area_size(90)
            .build_cartesian_2d(0.0..tmax, 250.0..t_hi)?;
        c3.configure_mesh()
            .x_desc("Time t (fs)")
            .y_desc("Temperature (K)")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;
        draw_dashed_segment(&mut c3, 0.0, 300.0, tmax, 300.0, 42, TEAL.stroke_width(2))?;
        draw_dashed_segment(&mut c3, 0.0, 500.0, tmax, 500.0, 42, ROYAL.stroke_width(2))?;
        c3.draw_series(LineSeries::new(
            t.iter().copied().zip(temp.iter().copied()),
            VERMILION.stroke_width(3),
        ))?
        .label("Crystal T(t)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], VERMILION.stroke_width(3)));
        c3.draw_series(std::iter::once(PathElement::new(
            vec![(0.0, 300.0), (0.0, 300.0)],
            TEAL.stroke_width(2),
        )))?
        .label("300 K Cooling Target")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], TEAL.stroke_width(2)));
        c3.draw_series(std::iter::once(PathElement::new(
            vec![(0.0, 500.0), (0.0, 500.0)],
            ROYAL.stroke_width(2),
        )))?
        .label("500 K Hard Clamp")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], ROYAL.stroke_width(2)));
        c3.configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .margin(12)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 17).into_font().color(&INK))
            .draw()?;

        root.present()?;
        Ok(())
    }

    render_dual(
        dir,
        "2_single_ion_dynamics",
        2200,
        1560,
        |r| render(r, t, depth, energy, temp),
        |r| render(r, t, depth, energy, temp),
    )
}

// =============================================================================
// FIGURE 3: 2-Panel 5-Phenomena Probabilities & Chemical Nitride Bond Breakdown
// =============================================================================
fn draw_fig3_probabilities_and_bonds(dir: &str) -> Res {
    let tbl = Table::read(&format!("{dir}/ensemble_probabilities.csv"))?;
    let g0 = |k: &str| tbl.col(k).first().copied().unwrap_or(0.0);

    let probs = [
        g0("diffuse_pct"),
        g0("trap_pct"),
        g0("reflect_pct"),
        g0("deviate_pct"),
        g0("sputter_pct"),
    ];
    let bonds = [
        g0("crn_compounds"),
        g0("fen_compounds"),
        g0("nin_compounds"),
        g0("interstitial_traps"),
        g0("sputtered_metal_atoms"),
    ];
    let total_ions = g0("total_ions");
    let angle = g0("angle_deg");

    fn render<DB: DrawingBackend>(
        root: DrawingArea<DB, Shift>,
        probs: [f64; 5],
        bonds: [f64; 5],
        total_ions: f64,
        angle: f64,
    ) -> Res
    where
        DB::ErrorType: 'static,
    {
        root.fill(&WHITE)?;
        let (banner, body) = root.split_vertically(96);
        draw_banner(
            &banner,
            "Fig. 3 | Interaction Probability Distribution & Nitride Chemical Bonding Audit",
            &format!(
                "1440-Atom AISI 316L Ensemble ({:.0} N+ Ions @ {:.1} deg) | CrN / FeN / NiN formation & surface sputtering",
                total_ions, angle
            ),
        )?;
        let (left, right) = body.split_horizontally(1100);

        let cats = ["Diffuse", "Trap", "Reflect", "Deviate", "Sputter"];
        let cols = [NAVY, TEAL, VERMILION, AMBER, ROYAL];

        let mut c1 = ChartBuilder::on(&left)
            .caption(
                "(a) Outcome Probability Distribution (%)",
                ("sans-serif", 24).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(58)
            .y_label_area_size(86)
            .build_cartesian_2d(0.0_f64..5.0_f64, 0.0_f64..108.0_f64)?;
        c1.configure_mesh()
            .disable_x_mesh()
            .x_labels(11)
            .x_label_formatter(&|x| {
                let idx = x.floor() as isize;
                if (x - (idx as f64 + 0.5)).abs() < 0.15 && (0..5).contains(&idx) {
                    cats[idx as usize].to_string()
                } else {
                    String::new()
                }
            })
            .y_desc("Probability (%)")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 19).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 21).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        for (i, (&pr, &col)) in probs.iter().zip(cols.iter()).enumerate() {
            let x0 = i as f64 + 0.16;
            let x1 = i as f64 + 0.84;
            c1.draw_series(std::iter::once(Rectangle::new(
                [(x0, 0.0), (x1, pr)],
                col.mix(0.88).filled(),
            )))?;
            c1.draw_series(std::iter::once(Text::new(
                format!("{pr:.1}%"),
                (i as f64 + 0.5, (pr + 3.2).min(103.0)),
                TextStyle::from(("sans-serif", 18).into_font().style(FontStyle::Bold))
                    .color(&INK)
                    .pos(Pos::new(HPos::Center, VPos::Bottom)),
            )))?;
        }

        // Panel (b): Chemical Compounds & Sputtered Substrate Atoms
        let b_names = [
            "CrN Nitride Bonds",
            "FeN Nitride Bonds",
            "NiN Nitride Bonds",
            "Interstitial Traps",
            "Sputtered Metal Atoms",
        ];
        let b_cols = [TEAL, NAVY, AMBER, SLATE, ROYAL];
        let b_max = bonds.iter().copied().fold(10.0_f64, f64::max) * 1.25;

        let mut c2 = ChartBuilder::on(&right)
            .caption(
                "(b) Chemical Compound Formation & Ejected Atoms",
                ("sans-serif", 24).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(58)
            .y_label_area_size(240)
            .build_cartesian_2d(0.0..b_max, 0.0_f64..5.5_f64)?;
        c2.configure_mesh()
            .x_desc("Count (Events)")
            .y_labels(5)
            .y_label_formatter(&|v| {
                let idx = (5.0 - v.round()) as isize;
                if (0..5).contains(&idx) {
                    b_names[idx as usize].to_string()
                } else {
                    String::new()
                }
            })
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        for (i, (&bv, &col)) in bonds.iter().zip(b_cols.iter()).enumerate() {
            let ym = 4.8 - i as f64;
            c2.draw_series(std::iter::once(Rectangle::new(
                [(0.0, ym - 0.30), (bv, ym + 0.30)],
                col.mix(0.86).filled(),
            )))?;
            c2.draw_series(std::iter::once(Text::new(
                format!("{bv:.0}"),
                (bv + b_max * 0.02, ym),
                TextStyle::from(("sans-serif", 18).into_font().style(FontStyle::Bold))
                    .color(&INK)
                    .pos(Pos::new(HPos::Left, VPos::Center)),
            )))?;
        }

        root.present()?;
        Ok(())
    }

    render_dual(
        dir,
        "3_probabilities_and_bonds",
        2200,
        1060,
        |r| render(r, probs, bonds, total_ions, angle),
        |r| render(r, probs, bonds, total_ions, angle),
    )
}

// =============================================================================
// FIGURE 4: 2-Panel Incident Angle Optimization + Analytical Fit Residuals
// =============================================================================
fn draw_fig4_angle_optimization(dir: &str) -> Res {
    let tbl = Table::read(&format!("{dir}/angle_sweep.csv"))?;
    let ang = tbl.col("angle_deg");
    let eff = tbl.col("hardening_efficiency_pct");
    let pred = tbl.col("model_predicted_pct");
    let resid = tbl.col("residual_pct");
    let trap = tbl.col("trap_pct");
    let refl = tbl.col("reflect_pct");
    let sput = tbl.col("sputter_pct");
    if ang.is_empty() {
        return Ok(());
    }

    fn render<DB: DrawingBackend>(
        root: DrawingArea<DB, Shift>,
        ang: &[f64],
        eff: &[f64],
        pred: &[f64],
        resid: &[f64],
        trap: &[f64],
        refl: &[f64],
        sput: &[f64],
    ) -> Res
    where
        DB::ErrorType: 'static,
    {
        root.fill(&WHITE)?;
        let (banner, body) = root.split_vertically(96);
        let x_hi = (ang.iter().copied().fold(20.0_f64, f64::max) * 1.04).max(1.0);
        draw_banner(
            &banner,
            &format!("Fig. 4 | 3-Level Adaptive Incident Angle Zoom Optimization (0 to {:.1} deg)", ang.iter().copied().fold(20.0_f64, f64::max)),
            "Multi-resolution parallel refinement: Level 1 (1.00 deg) -> Level 2 (0.10 deg) -> Level 3 (0.01 deg) on 1440-Atom 316L",
        )?;

        let (top, bot) = body.split_vertically(860);
        let (opt_i, &opt_eff) = eff
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or((0, &0.0));
        let opt_ang = ang[opt_i];

        let mut c1 = ChartBuilder::on(&top)
            .caption(
                "(a) Hardening Efficiency, Analytical Formula Fit & Loss Channels vs. Angle",
                ("sans-serif", 24).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(56)
            .y_label_area_size(88)
            .build_cartesian_2d(0.0_f64..x_hi, 0.0_f64..106.0_f64)?;
        c1.configure_mesh()
            .x_desc("Polar Incident Angle Relative to [001] Normal (degrees)")
            .y_desc("Probability / Efficiency (%)")
            .x_labels(10)
            .y_labels(6)
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 19).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 21).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        // Highlight crystallographic axes only when inside the active sweep window
        if x_hi > 46.0 {
            draw_dashed_segment(&mut c1, 45.0, 0.0, 45.0, 102.0, 22, SLATE.mix(0.55).stroke_width(2))?;
        }
        if x_hi > 56.0 {
            draw_dashed_segment(&mut c1, 54.74, 0.0, 54.74, 102.0, 22, SLATE.mix(0.55).stroke_width(2))?;
        }
        draw_dashed_segment(&mut c1, opt_ang, 0.0, opt_ang, opt_eff, 18, VERMILION.mix(0.65).stroke_width(2))?;

        let eff_pts: Vec<(f64, f64)> = ang.iter().copied().zip(eff.iter().copied()).collect();
        draw_shaded_area(&mut c1, &eff_pts, 0.0, NAVY.mix(0.12).filled())?;

        c1.draw_series(LineSeries::new(eff_pts.iter().copied(), NAVY.stroke_width(3)))?
            .label("Hardening Efficiency (Diffuse + Trap)")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], NAVY.stroke_width(3)));
        c1.draw_series(eff_pts.iter().map(|&p| Circle::new(p, 5, NAVY.filled())))?;

        c1.draw_series(LineSeries::new(
            ang.iter().copied().zip(pred.iter().copied()),
            INK.stroke_width(2),
        ))?
        .label("Fitted Analytical Model P_ret(theta)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], INK.stroke_width(2)));

        c1.draw_series(LineSeries::new(
            ang.iter().copied().zip(trap.iter().copied()),
            TEAL.stroke_width(2),
        ))?
        .label("Trap / Nitride (%)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], TEAL.stroke_width(2)));

        c1.draw_series(LineSeries::new(
            ang.iter().copied().zip(refl.iter().copied()),
            VERMILION.stroke_width(2),
        ))?
        .label("Reflection (%)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], VERMILION.stroke_width(2)));

        c1.draw_series(LineSeries::new(
            ang.iter().copied().zip(sput.iter().copied()),
            ROYAL.stroke_width(2),
        ))?
        .label("Sputtering (%)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], ROYAL.stroke_width(2)));

        c1.draw_series(std::iter::once(Circle::new(
            (opt_ang, opt_eff),
            9,
            VERMILION.filled(),
        )))?
        .label(format!("Ultra-Fine Optimal: {:.2} deg ({:.2}%)", opt_ang, opt_eff))
        .legend(|(x, y)| Circle::new((x + 13, y), 7, VERMILION.filled()));

        c1.configure_series_labels()
            .position(SeriesLabelPosition::LowerLeft)
            .margin(14)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 17).into_font().color(&INK))
            .draw()?;

        // Panel (b): Model Fit Residuals
        let rmax = resid
            .iter()
            .copied()
            .map(f64::abs)
            .fold(1.0_f64, f64::max)
            * 1.35;
        let mut c2 = ChartBuilder::on(&bot)
            .caption(
                "(b) Analytical Model Fit Residuals (MD Observed - Model Predicted)",
                ("sans-serif", 22).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(52)
            .y_label_area_size(88)
            .build_cartesian_2d(0.0_f64..x_hi, -rmax..rmax)?;
        c2.configure_mesh()
            .x_desc("Incident Angle (degrees)")
            .y_desc("Residual (%)")
            .x_labels(10)
            .y_labels(5)
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;
        draw_dashed_segment(&mut c2, 0.0, 0.0, x_hi, 0.0, 44, SLATE.stroke_width(2))?;
        c2.draw_series(LineSeries::new(
            ang.iter().copied().zip(resid.iter().copied()),
            TEAL.stroke_width(2),
        ))?;
        c2.draw_series(
            ang.iter()
                .zip(resid.iter())
                .map(|(&x, &y)| Circle::new((x, y), 5, TEAL.filled())),
        )?;

        root.present()?;
        Ok(())
    }

    render_dual(
        dir,
        "4_angle_optimization",
        2200,
        1420,
        |r| render(r, ang, eff, pred, resid, trap, refl, sput),
        |r| render(r, ang, eff, pred, resid, trap, refl, sput),
    )
}

// =============================================================================
// FIGURE 5: 2-Panel 20-Layer Depth Profile N(z) & Arrhenius Law D(T)
// =============================================================================
fn draw_fig5_depth_and_arrhenius(dir: &str) -> Res {
    let tbl = Table::read(&format!("{dir}/depth_profile.csv"))?;
    let z = tbl.col("depth_center_a");
    let frac = tbl.col("ion_fraction_pct");
    if z.is_empty() {
        return Ok(());
    }

    fn render<DB: DrawingBackend>(
        root: DrawingArea<DB, Shift>,
        z: &[f64],
        frac: &[f64],
    ) -> Res
    where
        DB::ErrorType: 'static,
    {
        root.fill(&WHITE)?;
        let (banner, body) = root.split_vertically(96);
        draw_banner(
            &banner,
            "Fig. 5 | 20-Layer Nitrogen Implantation Depth Profile & Arrhenius Diffusion Law",
            "Depth distribution N(z) across the 1440-atom 316L crystal slab and interstitial N Arrhenius kinetics",
        )?;
        let (left, right) = body.split_horizontally(1100);

        // Panel (a): Depth histogram
        let zmax = z.last().copied().unwrap_or(36.0) + 2.0;
        let fmax = frac.iter().copied().fold(5.0_f64, f64::max) * 1.22;
        let dz = if z.len() >= 2 { (z[1] - z[0]).abs() } else { 1.8 };

        let mut c1 = ChartBuilder::on(&left)
            .caption(
                "(a) Implanted N+ Depth Distribution Across 20 Atomic Layers",
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(58)
            .y_label_area_size(86)
            .build_cartesian_2d(0.0..zmax, 0.0..fmax)?;
        c1.configure_mesh()
            .x_desc("Implantation Depth z Below Surface (A)")
            .y_desc("Implanted Ion Share (%)")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 19).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 21).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        for (&zc, &fv) in z.iter().zip(frac.iter()) {
            c1.draw_series(std::iter::once(Rectangle::new(
                [(zc - 0.40 * dz, 0.0), (zc + 0.40 * dz, fv)],
                NAVY.mix(0.82).filled(),
            )))?;
        }

        // Panel (b): Arrhenius Plot log10(D) vs 1000/T
        let arr_pts: Vec<(f64, f64)> = (0..=80)
            .map(|k| {
                let temp = 300.0 + (k as f64 / 80.0) * 600.0;
                (1000.0 / temp, arrhenius_diffusivity_cm2_s(temp).max(1e-30).log10())
            })
            .collect();
        let x_lo = arr_pts.last().map(|p| p.0).unwrap_or(1.1);
        let x_hi = arr_pts.first().map(|p| p.0).unwrap_or(3.4);
        let y_lo = arr_pts.first().map(|p| p.1).unwrap_or(-22.0) - 1.0;
        let y_hi = arr_pts.last().map(|p| p.1).unwrap_or(-8.0) + 1.0;

        let mut c2 = ChartBuilder::on(&right)
            .caption(
                "(b) Arrhenius Diffusivity Law: D(T) = D0 * exp(-Ea / k_B T)",
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(58)
            .y_label_area_size(90)
            .build_cartesian_2d(x_lo..x_hi, y_lo..y_hi)?;
        c2.configure_mesh()
            .x_desc("Inverse Temperature 1000 / T (K^-1)")
            .y_desc("log10(D [cm^2/s])")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 19).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 21).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        c2.draw_series(LineSeries::new(arr_pts.iter().copied(), VERMILION.stroke_width(3)))?
            .label("N in FCC 316L (Ea = 1.15 eV)")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], VERMILION.stroke_width(3)));

        let pt300 = (1000.0 / 300.0, arrhenius_diffusivity_cm2_s(300.0).log10());
        let pt500 = (1000.0 / 500.0, arrhenius_diffusivity_cm2_s(500.0).log10());
        c2.draw_series([
            Circle::new(pt300, 8, TEAL.filled()),
            Circle::new(pt500, 8, ROYAL.filled()),
        ])?;

        let badge = vec![
            "Arrhenius Operating Points".to_string(),
            format!("300 K: D = {:.2e} cm^2/s", arrhenius_diffusivity_cm2_s(300.0)),
            format!("500 K: D = {:.2e} cm^2/s", arrhenius_diffusivity_cm2_s(500.0)),
        ];
        draw_info_badge(&right, 130, 82, 340, &badge)?;

        c2.configure_series_labels()
            .position(SeriesLabelPosition::LowerLeft)
            .margin(14)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 17).into_font().color(&INK))
            .draw()?;

        root.present()?;
        Ok(())
    }

    render_dual(
        dir,
        "5_depth_and_arrhenius",
        2200,
        1060,
        |r| render(r, z, frac),
        |r| render(r, z, frac),
    )
}

// =============================================================================
// FIGURE 6: 2-Panel 5D L-SHADE Pareto Frontier & MD Verified Regimes
// =============================================================================
fn draw_fig6_optimization_pareto(dir: &str) -> Res {
    let p_opt = Table::read(&format!("{dir}/optimization_pareto.csv")).ok();
    let m_opt = Table::read(&format!("{dir}/optimization_md.csv")).ok();
    if p_opt.is_none() && m_opt.is_none() {
        return Ok(());
    }

    let p_sput = p_opt.as_ref().map(|t| t.col("sputter_pct").to_vec()).unwrap_or_default();
    let p_eff = p_opt.as_ref().map(|t| t.col("hardening_eff_pct").to_vec()).unwrap_or_default();
    let reg = m_opt.as_ref().map(|t| t.scol("regime").to_vec()).unwrap_or_default();
    let m_sput = m_opt.as_ref().map(|t| t.col("sputter_pct").to_vec()).unwrap_or_default();
    let m_eff = m_opt.as_ref().map(|t| t.col("hardening_eff_pct").to_vec()).unwrap_or_default();

    fn render<DB: DrawingBackend>(
        root: DrawingArea<DB, Shift>,
        p_sput: &[f64],
        p_eff: &[f64],
        reg: &[String],
        m_sput: &[f64],
        m_eff: &[f64],
    ) -> Res
    where
        DB::ErrorType: 'static,
    {
        root.fill(&WHITE)?;
        let (banner, body) = root.split_vertically(96);
        draw_banner(
            &banner,
            "Fig. 6 | 8D L-SHADE Pareto Frontier & 1440-Atom MD Regime Verification",
            "Multi-objective trade-off maximizing Hardening Efficiency while minimizing Surface Sputtering Damage",
        )?;
        let (left, right) = body.split_horizontally(1080);

        let smax = p_sput
            .iter()
            .chain(m_sput)
            .copied()
            .fold(10.0_f64, f64::max)
            * 1.2;

        let mut c1 = ChartBuilder::on(&left)
            .caption(
                "(a) Pareto Frontier: Hardening Efficiency vs. Sputtering",
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(58)
            .y_label_area_size(86)
            .build_cartesian_2d(0.0..smax, 0.0_f64..104.0_f64)?;
        c1.configure_mesh()
            .x_desc("Surface Sputtering Damage (%) [Lower is Better]")
            .y_desc("Hardening Efficiency (%) [Higher is Better]")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        if !p_sput.is_empty() {
            let mut pairs: Vec<(f64, f64)> = p_sput.iter().copied().zip(p_eff.iter().copied()).collect();
            pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            c1.draw_series(LineSeries::new(pairs.iter().copied(), SLATE.stroke_width(2)))?
                .label("Closed-Loop RBF L-SHADE Front")
                .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], SLATE.stroke_width(2)));
            c1.draw_series(pairs.iter().map(|&pt| Circle::new(pt, 4, SLATE.filled())))?;
        }
        if !m_sput.is_empty() {
            c1.draw_series(
                m_sput
                    .iter()
                    .zip(m_eff.iter())
                    .map(|(&s, &e)| Circle::new((s, e), 9, VERMILION.filled())),
            )?
            .label("1440-Atom MD Verified Designs")
            .legend(|(x, y)| Circle::new((x + 13, y), 7, VERMILION.filled()));
        }
        c1.configure_series_labels()
            .position(SeriesLabelPosition::LowerRight)
            .margin(14)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 17).into_font().color(&INK))
            .draw()?;

        // Panel (b): MD Regime Benchmark Horizontal Bars
        let n_reg = reg.len().max(1);
        let mut c2 = ChartBuilder::on(&right)
            .caption(
                "(b) 1440-Atom MD Verified Regimes (Efficiency vs. Sputter)",
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(58)
            .y_label_area_size(250)
            .build_cartesian_2d(0.0_f64..115.0_f64, 0.0..(n_reg as f64 + 0.5))?;
        c2.configure_mesh()
            .x_desc("Percentage (%)")
            .y_labels(n_reg)
            .y_label_formatter(&|v| {
                let idx = (n_reg as isize) - (v.round() as isize);
                if idx >= 0 && (idx as usize) < reg.len() {
                    reg[idx as usize].clone()
                } else {
                    String::new()
                }
            })
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 17).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        for (i, (&ev, &sv)) in m_eff.iter().zip(m_sput.iter()).enumerate().take(reg.len()) {
            let yc = (n_reg - i) as f64 - 0.1;
            c2.draw_series(std::iter::once(Rectangle::new(
                [(0.0, yc - 0.02), (ev, yc + 0.24)],
                TEAL.mix(0.90).filled(),
            )))?;
            c2.draw_series(std::iter::once(Rectangle::new(
                [(0.0, yc - 0.28), (sv, yc - 0.02)],
                ROYAL.mix(0.90).filled(),
            )))?;
            c2.draw_series(std::iter::once(Text::new(
                format!("{ev:.1}% / {sv:.1}%"),
                (ev + 1.8, yc + 0.02),
                TextStyle::from(("sans-serif", 16).into_font().style(FontStyle::Bold))
                    .color(&INK)
                    .pos(Pos::new(HPos::Left, VPos::Center)),
            )))?;
        }
        c2.draw_series(std::iter::once(Rectangle::new([(0.0, 0.0), (0.0, 0.0)], TEAL.filled())))?
            .label("Hardening Efficiency (%)")
            .legend(|(x, y)| Rectangle::new([(x, y - 6), (x + 22, y + 6)], TEAL.filled()));
        c2.draw_series(std::iter::once(Rectangle::new([(0.0, 0.0), (0.0, 0.0)], ROYAL.filled())))?
            .label("Sputtering Damage (%)")
            .legend(|(x, y)| Rectangle::new([(x, y - 6), (x + 22, y + 6)], ROYAL.filled()));
        c2.configure_series_labels()
            .position(SeriesLabelPosition::LowerRight)
            .margin(14)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 17).into_font().color(&INK))
            .draw()?;

        root.present()?;
        Ok(())
    }

    render_dual(
        dir,
        "6_optimization_pareto",
        2200,
        1080,
        |r| render(r, &p_sput, &p_eff, &reg, &m_sput, &m_eff),
        |r| render(r, &p_sput, &p_eff, &reg, &m_sput, &m_eff),
    )
}

// =============================================================================
// FIGURE 7: 3-Panel 5D L-SHADE Convergence, Lehmer Memory & Sensitivity Ranking
// =============================================================================
fn draw_fig7_lshade_convergence_sensitivity(dir: &str) -> Res {
    let conv = Table::read(&format!("{dir}/optimization_convergence.csv")).ok();
    let sens = Table::read(&format!("{dir}/optimization_sensitivity.csv")).ok();
    if conv.is_none() && sens.is_none() {
        return Ok(());
    }

    let empty_f: &[f64] = &[];
    let empty_s: &[String] = &[];
    let gx = conv.as_ref().map_or(empty_f, |t| t.col("generation"));
    let pop = conv.as_ref().map_or(empty_f, |t| t.col("pop_size"));
    let beff = conv.as_ref().map_or(empty_f, |t| t.col("best_eff_pct"));
    let bsc = conv.as_ref().map_or(empty_f, |t| t.col("best_score"));
    let mf = conv.as_ref().map_or(empty_f, |t| t.col("mean_f"));
    let mcr = conv.as_ref().map_or(empty_f, |t| t.col("mean_cr"));
    let params = sens.as_ref().map_or(empty_s, |t| t.scol("parameter"));
    let optv = sens.as_ref().map_or(empty_f, |t| t.col("opt_value"));
    let deff = sens.as_ref().map_or(empty_f, |t| t.col("deff_per_10pct_span"));
    let imp = sens.as_ref().map_or(empty_f, |t| t.col("importance_pct"));

    #[allow(clippy::too_many_arguments)]
    fn render<DB: DrawingBackend>(
        root: DrawingArea<DB, Shift>,
        gx: &[f64],
        pop: &[f64],
        beff: &[f64],
        bsc: &[f64],
        mf: &[f64],
        mcr: &[f64],
        params: &[String],
        optv: &[f64],
        deff: &[f64],
        imp: &[f64],
    ) -> Res
    where
        DB::ErrorType: 'static,
    {
        root.fill(&WHITE)?;
        let (banner, body) = root.split_vertically(96);
        draw_banner(
            &banner,
            &format!("Fig. 7 | {}D L-SHADE Convergence Dynamics & Local Sensitivity Elasticity Audit", params.len().max(8)),
            "Self-adaptive DE/current-to-pbest/1/bin (LHS + LPSR + Lehmer memory) & centered finite-difference ranking",
        )?;
        let (left, right) = body.split_horizontally(1120);
        let (lt, lb) = left.split_vertically(560);

        let xmax = gx.iter().copied().fold(150.0_f64, f64::max).max(10.0);
        let ymax = beff.iter().chain(bsc).copied().fold(100.0_f64, f64::max) * 1.08;
        let ymin = beff.iter().chain(bsc).copied().fold(ymax, f64::min).min(50.0) - 5.0;
        let y_lo_c1 = if ymin < 0.0 { ymin } else { ymin.max(0.0) };

        let mut c1 = ChartBuilder::on(&lt)
            .caption(
                &format!("(a) {}D L-SHADE Convergence (Hardening Efficiency & Score)", params.len().max(8)),
                ("sans-serif", 22).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(20)
            .x_label_area_size(48)
            .y_label_area_size(84)
            .build_cartesian_2d(0.0..xmax, y_lo_c1..ymax)?;
        c1.configure_mesh()
            .x_desc("Generation")
            .y_desc("Efficiency (%) / Score")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 19).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;
        if !gx.is_empty() {
            let pts: Vec<(f64, f64)> = gx.iter().copied().zip(beff.iter().copied()).collect();
            draw_shaded_area(&mut c1, &pts, y_lo_c1, NAVY.mix(0.12).filled())?;
            c1.draw_series(LineSeries::new(pts, NAVY.stroke_width(3)))?
                .label("Best Hardening Eff (%)")
                .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 24, y)], NAVY.stroke_width(3)));
            c1.draw_series(LineSeries::new(
                gx.iter().copied().zip(bsc.iter().copied()),
                TEAL.stroke_width(2),
            ))?
            .label("Composite Objective Score")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 24, y)], TEAL.stroke_width(2)));
        }
        c1.configure_series_labels()
            .position(SeriesLabelPosition::LowerRight)
            .margin(12)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 16).into_font().color(&INK))
            .draw()?;

        let mut c2 = ChartBuilder::on(&lb)
            .caption(
                "(b) Adaptive Lehmer Memories (M_F, M_CR) & LPSR Population",
                ("sans-serif", 22).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(20)
            .x_label_area_size(50)
            .y_label_area_size(84)
            .build_cartesian_2d(0.0..xmax, 0.0_f64..1.12_f64)?;
        c2.configure_mesh()
            .x_desc("Generation")
            .y_desc("Control / Pop Fraction")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 19).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;
        if !gx.is_empty() {
            let p0 = pop.first().copied().unwrap_or(1.0).max(1.0);
            c2.draw_series(LineSeries::new(
                gx.iter().copied().zip(pop.iter().map(|&p| p / p0)),
                TEAL.stroke_width(2),
            ))?
            .label("LPSR Pop Fraction")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 24, y)], TEAL.stroke_width(2)));
            c2.draw_series(LineSeries::new(
                gx.iter().copied().zip(mcr.iter().copied()),
                ROYAL.stroke_width(3),
            ))?
            .label("Crossover Memory M_CR")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 24, y)], ROYAL.stroke_width(3)));
            c2.draw_series(LineSeries::new(
                gx.iter().copied().zip(mf.iter().copied()),
                VERMILION.stroke_width(3),
            ))?
            .label("Scale Memory M_F")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 24, y)], VERMILION.stroke_width(3)));
        }
        c2.configure_series_labels()
            .position(SeriesLabelPosition::LowerLeft)
            .margin(12)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 16).into_font().color(&INK))
            .draw()?;

        // Panel (c): 5D Parameter Sensitivity Importance
        let np = params.len().max(1);
        let max_imp = imp.iter().copied().fold(25.0_f64, f64::max) * 1.55;
        let mut c3 = ChartBuilder::on(&right)
            .caption(
                &format!("(c) {}D Parameter Importance & Directional Elasticity", params.len().max(8)),
                ("sans-serif", 22).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(54)
            .y_label_area_size(195)
            .build_cartesian_2d(0.0..max_imp, 0.5..(np as f64 + 0.5))?;
        c3.configure_mesh()
            .x_desc("Relative Sensitivity Importance (%)")
            .y_labels(np + 2)
            .y_label_formatter(&|v| {
                if (v - v.round()).abs() > 1e-3 {
                    return String::new();
                }
                let idx = (np as isize) - (v.round() as isize);
                if idx >= 0 && (idx as usize) < params.len() {
                    params[idx as usize].clone()
                } else {
                    String::new()
                }
            })
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        for (i, _) in params.iter().enumerate() {
            let v_imp = imp.get(i).copied().unwrap_or(0.0);
            let v_deff = deff.get(i).copied().unwrap_or(0.0);
            let v_opt = optv.get(i).copied().unwrap_or(0.0);
            let yc = (np - i) as f64;
            let col = if v_deff.abs() < 0.08 {
                SLATE
            } else if v_deff > 0.0 {
                TEAL
            } else {
                VERMILION
            };
            c3.draw_series(std::iter::once(Rectangle::new(
                [(0.0, yc - 0.28), (v_imp, yc + 0.28)],
                col.mix(0.88).filled(),
            )))?;
            c3.draw_series(std::iter::once(Text::new(
                format!("{v_imp:.1}% (dEff {v_deff:+.1}% | opt={v_opt:.2})"),
                (v_imp + max_imp * 0.02, yc),
                TextStyle::from(("sans-serif", 16).into_font().style(FontStyle::Bold))
                    .color(&INK)
                    .pos(Pos::new(HPos::Left, VPos::Center)),
            )))?;
        }

        root.present()?;
        Ok(())
    }

    render_dual(
        dir,
        "7_lshade_convergence_sensitivity",
        2200,
        1200,
        |r| render(r, gx, pop, beff, bsc, mf, mcr, params, optv, deff, imp),
        |r| render(r, gx, pop, beff, bsc, mf, mcr, params, optv, deff, imp),
    )
}

// =============================================================================
// FIGURE 8: 2-Panel Sequential Cumulative-Dose Fluence & Nitride Saturation
// =============================================================================
fn draw_fig8_cumulative_dose(dir: &str) -> Res {
    let tbl = Table::read(&format!("{dir}/dose_evolution.csv"))?;
    let flu = tbl.col("fluence_1e15_cm2");
    let n_at = tbl.col("nitrogen_at_pct");
    let crn = tbl.col("crn_bonds");
    let fen = tbl.col("fen_bonds");
    let sput = tbl.col("cumulative_sputtered_metal");
    let y_sput = tbl.col("sputter_yield");
    if flu.is_empty() {
        return Ok(());
    }

    #[allow(clippy::too_many_arguments)]
    fn render<DB: DrawingBackend>(
        root: DrawingArea<DB, Shift>,
        flu: &[f64],
        n_at: &[f64],
        crn: &[f64],
        fen: &[f64],
        sput: &[f64],
        y_sput: &[f64],
    ) -> Res
    where
        DB::ErrorType: 'static,
    {
        root.fill(&WHITE)?;
        let (banner, body) = root.split_vertically(96);
        draw_banner(
            &banner,
            "Fig. 8 | Sequential Cumulative-Dose Plasma Nitriding Evolution (1440-Atom EAM-ZBL)",
            "Real-time surface nitrogen uptake (at.%), CrN/FeN nitride buildup, and dynamic sputtering yield vs. ion fluence",
        )?;
        let (left, right) = body.split_horizontally(1100);

        let fmax = flu.last().copied().unwrap_or(10.0).max(0.5) * 1.04;
        let ymax_l = n_at
            .iter()
            .chain(crn)
            .chain(fen)
            .copied()
            .fold(10.0_f64, f64::max)
            * 1.18;

        let mut c1 = ChartBuilder::on(&left)
            .caption(
                "(a) Surface Nitrogen Uptake (at.%) & Nitride Compound Growth",
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(58)
            .y_label_area_size(86)
            .build_cartesian_2d(0.0..fmax, 0.0..ymax_l)?;
        c1.configure_mesh()
            .x_desc("Cumulative Ion Fluence (x10^15 ions/cm^2)")
            .y_desc("Concentration (at.%) / Bond Count")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        let n_pts: Vec<(f64, f64)> = flu.iter().copied().zip(n_at.iter().copied()).collect();
        draw_shaded_area(&mut c1, &n_pts, 0.0, NAVY.mix(0.12).filled())?;
        c1.draw_series(LineSeries::new(n_pts, NAVY.stroke_width(3)))?
            .label("Retained Nitrogen (at.%)")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], NAVY.stroke_width(3)));
        c1.draw_series(LineSeries::new(
            flu.iter().copied().zip(crn.iter().copied()),
            TEAL.stroke_width(3),
        ))?
        .label("Cumulative CrN Bonds")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], TEAL.stroke_width(3)));
        c1.draw_series(LineSeries::new(
            flu.iter().copied().zip(fen.iter().copied()),
            AMBER.stroke_width(2),
        ))?
        .label("Cumulative FeN Bonds")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], AMBER.stroke_width(2)));

        c1.configure_series_labels()
            .position(SeriesLabelPosition::UpperLeft)
            .margin(14)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 17).into_font().color(&INK))
            .draw()?;

        // Panel (b): Cumulative Sputtered Metal Atoms & Dynamic Sputtering Yield
        let smax = sput.iter().copied().fold(4.0_f64, f64::max) * 1.25;
        let y_scale = smax / y_sput.iter().copied().fold(0.2_f64, f64::max).max(0.05) * 0.72;

        let mut c2 = ChartBuilder::on(&right)
            .caption(
                "(b) Cumulative Surface Erosion & Dynamic Sputtering Yield",
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(58)
            .y_label_area_size(86)
            .build_cartesian_2d(0.0..fmax, 0.0..smax)?;
        c2.configure_mesh()
            .x_desc("Cumulative Ion Fluence (x10^15 ions/cm^2)")
            .y_desc("Sputtered Metal Atoms / Scaled Yield")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        let sp_pts: Vec<(f64, f64)> = flu.iter().copied().zip(sput.iter().copied()).collect();
        draw_shaded_area(&mut c2, &sp_pts, 0.0, ROYAL.mix(0.14).filled())?;
        c2.draw_series(LineSeries::new(sp_pts, ROYAL.stroke_width(3)))?
            .label("Cumulative Sputtered Metal Atoms")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], ROYAL.stroke_width(3)));
        c2.draw_series(LineSeries::new(
            flu.iter().copied().zip(y_sput.iter().map(|&v| v * y_scale)),
            VERMILION.stroke_width(2),
        ))?
        .label(format!("Dynamic Sputter Yield (x{y_scale:.1})"))
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], VERMILION.stroke_width(2)));

        c2.configure_series_labels()
            .position(SeriesLabelPosition::UpperLeft)
            .margin(14)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 17).into_font().color(&INK))
            .draw()?;

        root.present()?;
        Ok(())
    }

    render_dual(
        dir,
        "8_cumulative_dose",
        2200,
        1060,
        |r| render(r, flu, n_at, crn, fen, sput, y_sput),
        |r| render(r, flu, n_at, crn, fen, sput, y_sput),
    )
}

/// Draws publication-grade Q1 figures for the 800-Trial Independent Repeat Protocol:
/// - Fig. 9 (`9_trials_800_convergence.{png,svg}`): Running cumulative probability convergence (n=1..800) & 16-batch stability
/// - Fig. 10 (`10_trials_800_comprehensive.{png,svg}`): Final 800-trial probabilities with 95% Wilson CI & 2D (x,y) crystal impact map
pub fn draw_trials_800(dir: &str) -> Res {
    ensure_font()?;
    if Path::new(&format!("{dir}/cumulative_trials_evolution.csv")).exists()
        && Path::new(&format!("{dir}/batch_stability.csv")).exists()
    {
        draw_fig9_trials_convergence(dir)?;
    }
    if Path::new(&format!("{dir}/final_trials_probabilities.csv")).exists()
        && Path::new(&format!("{dir}/all_trials.csv")).exists()
    {
        draw_fig10_trials_comprehensive(dir)?;
    }
    Ok(())
}

// =============================================================================
// FIGURE 9: 800-Trial Cumulative Probability Convergence & 16x50 Batch Stability
// =============================================================================
fn draw_fig9_trials_convergence(dir: &str) -> Res {
    let cum = Table::read(&format!("{dir}/cumulative_trials_evolution.csv"))?;
    let bat = Table::read(&format!("{dir}/batch_stability.csv"))?;

    let ns = cum.col("n_trials");
    let pd = cum.col("pct_diffuse");
    let pt = cum.col("pct_trap");
    let pr = cum.col("pct_reflect");
    let pv = cum.col("pct_deviate");
    let ps = cum.col("pct_sputter");
    let bi = bat.col("batch_idx");
    let bn = bat.col("n_trials");
    let beff = bat.col("hardening_eff_pct");
    let bsput = bat.col("sputter_pct");
    let brefl = bat.col("reflect_pct");

    if ns.is_empty() {
        return Ok(());
    }

    #[allow(clippy::too_many_arguments)]
    fn render<DB: DrawingBackend>(
        root: DrawingArea<DB, Shift>,
        ns: &[f64],
        pd: &[f64],
        pt: &[f64],
        pr: &[f64],
        pv: &[f64],
        ps: &[f64],
        bi: &[f64],
        bn: &[f64],
        beff: &[f64],
        bsput: &[f64],
        brefl: &[f64],
    ) -> Res
    where
        DB::ErrorType: 'static,
    {
        root.fill(&WHITE)?;
        let (banner, body) = root.split_vertically(96);
        let n_tot = ns.last().copied().unwrap_or(800.0);
        draw_banner(
            &banner,
            &format!("Fig. 9 | {n_tot:.0}-Trial Independent Repeat Protocol: Convergence & Batch Homogeneity"),
            &format!("Running cumulative 5-reaction probabilities P_i(n) and inter-runner stability across {} parallel runners ({:.0} trials/runner)", bi.len().max(1), bn.first().copied().unwrap_or(40.0)),
        )?;
        let (top, bot) = body.split_vertically(660);

        // Panel (a): Running Cumulative Probabilities P_i(n)
        let mut c1 = ChartBuilder::on(&top)
            .caption(
                "(a) Cumulative Probability Stabilization Across Independent Trials (n = 1 .. N)",
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(56)
            .y_label_area_size(86)
            .build_cartesian_2d(1.0..n_tot.max(10.0), 0.0_f64..104.0_f64)?;
        c1.configure_mesh()
            .x_desc("Cumulative Trial Count n")
            .y_desc("Running Probability (%)")
            .x_labels(10)
            .y_labels(6)
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        let series: [(&str, &[f64], RGBColor); 5] = [
            ("Diffuse (%)", pd, NAVY),
            ("Trap / Nitride (%)", pt, TEAL),
            ("Reflect (%)", pr, VERMILION),
            ("Deviate (%)", pv, AMBER),
            ("Sputter (%)", ps, ROYAL),
        ];
        for (lbl, ys, col) in series {
            c1.draw_series(LineSeries::new(
                ns.iter().copied().zip(ys.iter().copied()),
                col.stroke_width(3),
            ))?
            .label(lbl)
            .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], col.stroke_width(3)));
        }
        c1.configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .margin(14)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 17).into_font().color(&INK))
            .draw()?;

        // Panel (b): 16-Batch Stability (50 Trials per Stage)
        let nb = bi.last().copied().unwrap_or(16.0).max(2.0);
        let eff_mean = beff.iter().sum::<f64>() / beff.len().max(1) as f64;
        let mut c2 = ChartBuilder::on(&bot)
            .caption(
                &format!("(b) Parallel Runner Stability ({} Independent Runners x {:.0} Trials/Runner)", bi.len().max(1), bn.first().copied().unwrap_or(40.0)),
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(56)
            .y_label_area_size(86)
            .build_cartesian_2d(0.5..(nb + 0.5), 0.0_f64..104.0_f64)?;
        c2.configure_mesh()
            .x_desc("Independent Parallel Runner Batch Index (1 .. N_runners)")
            .y_desc("Batch Outcome Share (%)")
            .x_labels(bi.len().clamp(4, 20))
            .y_labels(6)
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        draw_dashed_segment(&mut c2, 0.5, eff_mean, nb + 0.5, eff_mean, 32, SLATE.stroke_width(2))?;
        for ((&b, &ev), (&rv, &sv)) in bi.iter().zip(beff.iter()).zip(brefl.iter().zip(bsput.iter())) {
            c2.draw_series(std::iter::once(Rectangle::new(
                [(b - 0.30, 0.0), (b + 0.30, ev)],
                NAVY.mix(0.28).filled(),
            )))?;
            let _ = (rv, sv);
        }
        c2.draw_series(LineSeries::new(
            bi.iter().copied().zip(beff.iter().copied()),
            NAVY.stroke_width(3),
        ))?
        .label(format!("Hardening Eff (Diffuse+Trap, Mean={eff_mean:.1}%)"))
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], NAVY.stroke_width(3)));
        c2.draw_series(bi.iter().zip(beff.iter()).map(|(&x, &y)| Circle::new((x, y), 5, NAVY.filled())))?;

        c2.draw_series(LineSeries::new(
            bi.iter().copied().zip(brefl.iter().copied()),
            VERMILION.stroke_width(2),
        ))?
        .label("Reflect (%)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], VERMILION.stroke_width(2)));
        c2.draw_series(LineSeries::new(
            bi.iter().copied().zip(bsput.iter().copied()),
            ROYAL.stroke_width(2),
        ))?
        .label("Sputter (%)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 26, y)], ROYAL.stroke_width(2)));

        c2.configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .margin(14)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 17).into_font().color(&INK))
            .draw()?;

        root.present()?;
        Ok(())
    }

    render_dual(
        dir,
        "9_trials_800_convergence",
        2200,
        1420,
        |r| render(r, ns, pd, pt, pr, pv, ps, bi, bn, beff, bsput, brefl),
        |r| render(r, ns, pd, pt, pr, pv, ps, bi, bn, beff, bsput, brefl),
    )
}

// =============================================================================
// FIGURE 10: Final 800-Trial Probabilities (95% Wilson CI) & 2D (x,y) Impact Map
// =============================================================================
fn draw_fig10_trials_comprehensive(dir: &str) -> Res {
    let ptbl = Table::read(&format!("{dir}/final_trials_probabilities.csv"))?;
    let atbl = Table::read(&format!("{dir}/all_trials.csv"))?;

    let cnts = ptbl.col("count");
    let pcts = ptbl.col("probability_pct");
    let los = ptbl.col("wilson_95_lo_pct");
    let his = ptbl.col("wilson_95_hi_pct");
    let n_tot = ptbl.col("total_trials").first().copied().unwrap_or(800.0);

    let xs = atbl.col("init_x_a");
    let ys = atbl.col("init_y_a");
    let codes = atbl.col("outcome_code");

    if pcts.len() < 5 {
        return Ok(());
    }

    #[allow(clippy::too_many_arguments)]
    fn render<DB: DrawingBackend>(
        root: DrawingArea<DB, Shift>,
        cnts: &[f64],
        pcts: &[f64],
        los: &[f64],
        his: &[f64],
        n_tot: f64,
        xs: &[f64],
        ys: &[f64],
        codes: &[f64],
    ) -> Res
    where
        DB::ErrorType: 'static,
    {
        root.fill(&WHITE)?;
        let (banner, body) = root.split_vertically(96);
        draw_banner(
            &banner,
            &format!("Fig. 10 | Comprehensive {n_tot:.0}-Trial Statistical Probabilities & Surface Impact Map"),
            "Exact 5-reaction counts & 95% Wilson Confidence Intervals (left) and 2D (001) AISI 316L impact-site outcome map (right)",
        )?;
        let (left, right) = body.split_horizontally(1120);

        let cats = ["Diffuse", "Trap", "Reflect", "Deviate", "Sputter"];
        let cols = [NAVY, TEAL, VERMILION, AMBER, ROYAL];

        // Panel (a): Final Probability Bars + 95% Wilson Error Bars + Exact Counts
        let mut c1 = ChartBuilder::on(&left)
            .caption(
                &format!("(a) Final {n_tot:.0}-Trial Reaction Probabilities (with 95% Wilson CI)"),
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(58)
            .y_label_area_size(86)
            .build_cartesian_2d(0.0_f64..5.0_f64, 0.0_f64..110.0_f64)?;
        c1.configure_mesh()
            .disable_x_mesh()
            .x_labels(11)
            .x_label_formatter(&|x| {
                let idx = x.floor() as isize;
                if (x - (idx as f64 + 0.5)).abs() < 0.15 && (0..5).contains(&idx) {
                    cats[idx as usize].to_string()
                } else {
                    String::new()
                }
            })
            .y_desc("Probability (%)")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 19).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        for (i, &col) in cols.iter().enumerate() {
            let p = pcts[i];
            let lo = los[i];
            let hi = his[i];
            let cnt = cnts[i];
            let xm = i as f64 + 0.5;
            c1.draw_series(std::iter::once(Rectangle::new(
                [(i as f64 + 0.16, 0.0), (i as f64 + 0.84, p)],
                col.mix(0.86).filled(),
            )))?;
            // 95% Wilson error bar
            c1.draw_series(std::iter::once(PathElement::new(
                vec![(xm, lo), (xm, hi)],
                INK.stroke_width(3),
            )))?;
            c1.draw_series(std::iter::once(PathElement::new(
                vec![(xm - 0.09, lo), (xm + 0.09, lo)],
                INK.stroke_width(2),
            )))?;
            c1.draw_series(std::iter::once(PathElement::new(
                vec![(xm - 0.09, hi), (xm + 0.09, hi)],
                INK.stroke_width(2),
            )))?;
            c1.draw_series(std::iter::once(Text::new(
                format!("{p:.1}% ({cnt:.0})"),
                (xm, (hi + 2.8).min(105.0)),
                TextStyle::from(("sans-serif", 17).into_font().style(FontStyle::Bold))
                    .color(&INK)
                    .pos(Pos::new(HPos::Center, VPos::Bottom)),
            )))?;
        }

        // Panel (b): 2D Surface Impact Map (x0, y0) Colored by 5 Reactions
        let xmax = xs.iter().copied().fold(21.54_f64, f64::max).max(10.0);
        let ymax = ys.iter().copied().fold(21.54_f64, f64::max).max(10.0);
        let mut c2 = ChartBuilder::on(&right)
            .caption(
                "(b) 2D (001) Surface Impact-Site Map Across All Trials",
                ("sans-serif", 23).into_font().style(FontStyle::Bold).color(&INK),
            )
            .margin(24)
            .x_label_area_size(58)
            .y_label_area_size(86)
            .build_cartesian_2d(0.0..xmax, 0.0..ymax)?;
        c2.configure_mesh()
            .x_desc("Surface Impact Coordinate x0 (A)")
            .y_desc("Surface Impact Coordinate y0 (A)")
            .light_line_style(GRID_MINOR)
            .bold_line_style(GRID_MAJOR)
            .axis_style(INK.stroke_width(2))
            .label_style(("sans-serif", 18).into_font().color(&INK))
            .axis_desc_style(("sans-serif", 20).into_font().style(FontStyle::Bold).color(&INK))
            .draw()?;

        for (code_idx, (&lbl, &col)) in cats.iter().zip(cols.iter()).enumerate() {
            let target_code = (code_idx + 1) as u8;
            let pts: Vec<(f64, f64)> = xs
                .iter()
                .zip(ys.iter())
                .zip(codes.iter())
                .filter(|((_, _), c)| (**c).round() as u8 == target_code)
                .map(|((&x, &y), _)| (x, y))
                .collect();
            c2.draw_series(pts.into_iter().map(|pt| Circle::new(pt, 5, col.mix(0.85).filled())))?
                .label(lbl)
                .legend(move |(x, y)| Circle::new((x + 12, y), 6, col.filled()));
        }
        c2.configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .margin(12)
            .background_style(BADGE_BG.mix(0.94))
            .border_style(BADGE_BORDER)
            .label_font(("sans-serif", 16).into_font().color(&INK))
            .draw()?;

        root.present()?;
        Ok(())
    }

    render_dual(
        dir,
        "10_trials_800_comprehensive",
        2200,
        1060,
        |r| render(r, cnts, pcts, los, his, n_tot, xs, ys, codes),
        |r| render(r, cnts, pcts, los, his, n_tot, xs, ys, codes),
    )
}
