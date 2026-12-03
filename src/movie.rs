//! High-definition Atomistic 3D Visualization & Video Engine (v2.5):
//! - Compact binary trajectory (`movie.bin`, magic `PN316L02`) storing per-atom dynamic event states
//! - OVITO / VMD extended `.xyz` export
//! - 60-FPS WebGL2 3D Atomistic Studio (`viewer.html`) with interactive Legend & Dim-Lattice mode
//! - Pure-Rust HD 1280x720 3D shaded sphere renderer (`movie.mp4`, `movie.gif`, `still_*.png`)
//!   with anti-aliased TrueType (`DejaVuSans.ttf` via `ab_glyph`) Scientific Color Legend Table,
//!   live per-frame event counters, 3D chemical bond lines, and 3-channel oscilloscope
//! - 1280x720 4-panel animated dashboard video (`ensemble_anim.mp4`, `ensemble_anim.gif`)
//!   tracking the 10,000-ion ensemble evolution over strictly uniform time steps

use crate::classifier::IonOutcome;
use crate::physics::Species;
use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use plotters::prelude::*;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

type Res<T = ()> = Result<T, Box<dyn std::error::Error>>;

const MAGIC_V2: &[u8; 8] = b"PN316L02";
const MAGIC: &[u8; 8] = b"PN316L03";
const EMBEDDED_FONT: &[u8] = include_bytes!("../assets/DejaVuSans.ttf");

const HD_W: usize = 1280;
const HD_H: usize = 720;
const SIDE_W: usize = 336;
const VIEW_W: usize = HD_W - SIDE_W; // 944 px 3D viewport
const HUD_H: usize = 156;
const VIEW_H: usize = HD_H - HUD_H; // 564 px 3D viewport

// =============================================================================
// UNIFIED SCIENTIFIC COLOR TABLE (IDENTICAL IN MP4, GIF, STILLS & WEBGL2)
// =============================================================================
const COL_FE: [u8; 3] = [138, 159, 178];       // Base Fe (70%) - Cool Steel Blue-Grey
const COL_CR: [u8; 3] = [36, 158, 98];         // Base Cr (18%) - Deep Emerald
const COL_NI: [u8; 3] = [212, 167, 44];        // Base Ni (12%) - Warm Metallic Gold

const COL_RECOIL: [u8; 3] = [255, 152, 0];     // Event 1: Cascade Recoil (KE > 1.5 eV or |dr| > 0.75 A)
const COL_BONDED: [u8; 3] = [0, 245, 212];     // Event 2: Chemically Bonded Nitride (CrN/FeN/NiN)
const COL_SPUT_M: [u8; 3] = [217, 70, 239];    // Event 3: Sputtered / Ejected Metal Atom

const COL_ION_FLIGHT: [u8; 3] = [248, 250, 252]; // Ion 4: In-Flight (Vacuum Approach)
const COL_ION_DIFF: [u8; 3] = [56, 189, 248];    // Ion 5: Diffusing / Channeling
const COL_ION_TRAP: [u8; 3] = [34, 255, 136];    // Ion 6: Trapped / Nitride Formed
const COL_ION_REFL: [u8; 3] = [255, 59, 92];     // Ion 7: Reflected / Deviated
const COL_ION_SPUT: [u8; 3] = [232, 121, 249];   // Ion 8: Sputter-Inducing Impact

#[inline]
fn color_for_atom_state(sp: Species, state: u8) -> [u8; 3] {
    match state {
        1 => COL_RECOIL,
        2 => COL_BONDED,
        3 => COL_SPUT_M,
        4 => COL_ION_FLIGHT,
        5 => COL_ION_DIFF,
        6 => COL_ION_TRAP,
        7 => COL_ION_REFL,
        8 => COL_ION_SPUT,
        _ => match sp {
            Species::Fe => COL_FE,
            Species::Cr => COL_CR,
            Species::Ni => COL_NI,
            Species::N => COL_ION_FLIGHT,
        },
    }
}

#[inline]
fn bonded_label(code: u8) -> &'static str {
    match code {
        1 => "FeN",
        2 => "CrN",
        3 => "NiN",
        _ => "None",
    }
}

#[derive(Clone, Debug)]
pub struct MovieFrame {
    pub t_fs: f32,
    pub temp_k: f32,
    pub ion_depth_a: f32,
    pub ion_energy_ev: f32,
    pub ion_outcome: u8,
    pub bonded_idx: i32,
    pub bonded_species: u8,
    pub recoil_count: u16,
    pub bonded_count: u16,
    pub sputtered_count: u16,
    /// Interleaved `[x0, y0, z0, ...]` in Angstroms for all atoms.
    pub pos_xyz: Vec<f32>,
    /// Per-atom dynamic event state (`0..=8`) matching the Unified Color Table.
    pub states: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct MovieData {
    pub n_atoms: u32,
    pub substrate_atoms: u32,
    pub lx: f32,
    pub ly: f32,
    pub lz: f32,
    pub voltage_kv: f32,
    pub angle_deg: f32,
    pub target_temp_k: f32,
    pub dt_frame_fs: f32,
    pub pos_inv_scale: f32,
    pub species: Vec<u8>,
    pub frames: Vec<MovieFrame>,
}

pub fn save_movie_bin(m: &MovieData, path: &str) -> Res {
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(MAGIC)?;
    w.write_all(&m.n_atoms.to_le_bytes())?;
    w.write_all(&m.substrate_atoms.to_le_bytes())?;
    for v in [
        m.lx,
        m.ly,
        m.lz,
        m.voltage_kv,
        m.angle_deg,
        m.target_temp_k,
        m.dt_frame_fs,
        m.pos_inv_scale.max(0.004),
    ] {
        w.write_all(&v.to_le_bytes())?;
    }
    w.write_all(&(m.frames.len() as u32).to_le_bytes())?;
    w.write_all(&m.species)?;

    for fr in &m.frames {
        w.write_all(&fr.t_fs.to_le_bytes())?;
        w.write_all(&fr.temp_k.to_le_bytes())?;
        w.write_all(&fr.ion_depth_a.to_le_bytes())?;
        w.write_all(&fr.ion_energy_ev.to_le_bytes())?;
        w.write_all(&[fr.ion_outcome, fr.bonded_species])?;
        w.write_all(&fr.bonded_idx.to_le_bytes())?;
        w.write_all(&fr.recoil_count.to_le_bytes())?;
        w.write_all(&fr.bonded_count.to_le_bytes())?;
        w.write_all(&fr.sputtered_count.to_le_bytes())?;
        // Dynamic i16 quantization: covers any crystal height (e.g. 413 A at 0.015 A precision) with zero clipping!
        let inv_s = m.pos_inv_scale.max(0.004);
        let q_scale = 1.0 / inv_s;
        for &c in &fr.pos_xyz {
            let q = (c * q_scale).clamp(-32767.0, 32767.0).round() as i16;
            w.write_all(&q.to_le_bytes())?;
        }
        w.write_all(&fr.states)?;
    }
    w.flush()?;
    Ok(())
}

pub fn load_movie_bin(path: &str) -> Res<MovieData> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    let is_v3 = if &magic == MAGIC {
        true
    } else if &magic == MAGIC_V2 {
        false
    } else {
        return Err("invalid movie.bin magic header (expected PN316L03 or PN316L02)".into());
    };
    let read_u32 = |rd: &mut BufReader<File>| -> Res<u32> {
        let mut b = [0u8; 4];
        rd.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    let read_i32 = |rd: &mut BufReader<File>| -> Res<i32> {
        let mut b = [0u8; 4];
        rd.read_exact(&mut b)?;
        Ok(i32::from_le_bytes(b))
    };
    let read_u16 = |rd: &mut BufReader<File>| -> Res<u16> {
        let mut b = [0u8; 2];
        rd.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    };
    let read_f32 = |rd: &mut BufReader<File>| -> Res<f32> {
        let mut b = [0u8; 4];
        rd.read_exact(&mut b)?;
        Ok(f32::from_le_bytes(b))
    };

    let n_atoms = read_u32(&mut r)?;
    let substrate_atoms = read_u32(&mut r)?;
    let lx = read_f32(&mut r)?;
    let ly = read_f32(&mut r)?;
    let lz = read_f32(&mut r)?;
    let voltage_kv = read_f32(&mut r)?;
    let angle_deg = read_f32(&mut r)?;
    let target_temp_k = read_f32(&mut r)?;
    let dt_frame_fs = read_f32(&mut r)?;
    let pos_inv_scale = if is_v3 { read_f32(&mut r)?.max(0.004) } else { 0.004 };
    let n_frames = read_u32(&mut r)? as usize;

    let mut species = vec![0u8; n_atoms as usize];
    r.read_exact(&mut species)?;

    let mut frames = Vec::with_capacity(n_frames);
    let mut raw_pos = vec![0u8; (n_atoms as usize) * 3 * 2];
    let mut b2 = [0u8; 2];

    for _ in 0..n_frames {
        let t_fs = read_f32(&mut r)?;
        let temp_k = read_f32(&mut r)?;
        let ion_depth_a = read_f32(&mut r)?;
        let ion_energy_ev = read_f32(&mut r)?;
        r.read_exact(&mut b2)?;
        let ion_outcome = b2[0];
        let bonded_species = b2[1];
        let bonded_idx = read_i32(&mut r)?;
        let recoil_count = read_u16(&mut r)?;
        let bonded_count = read_u16(&mut r)?;
        let sputtered_count = read_u16(&mut r)?;
        r.read_exact(&mut raw_pos)?;
        let mut states = vec![0u8; n_atoms as usize];
        r.read_exact(&mut states)?;

        let mut pos_xyz = Vec::with_capacity((n_atoms as usize) * 3);
        for chunk in raw_pos.chunks_exact(2) {
            let q = i16::from_le_bytes([chunk[0], chunk[1]]);
            pos_xyz.push(q as f32 * pos_inv_scale);
        }
        frames.push(MovieFrame {
            t_fs,
            temp_k,
            ion_depth_a,
            ion_energy_ev,
            ion_outcome,
            bonded_idx,
            bonded_species,
            recoil_count,
            bonded_count,
            sputtered_count,
            pos_xyz,
            states,
        });
    }

    Ok(MovieData {
        n_atoms,
        substrate_atoms,
        lx,
        ly,
        lz,
        voltage_kv,
        angle_deg,
        target_temp_k,
        dt_frame_fs,
        pos_inv_scale,
        species,
        frames,
    })
}

/// Exports extended `.xyz` trajectory (with per-atom `event_state` column) for OVITO & VMD.
pub fn write_xyz(m: &MovieData, path: &str) -> Res {
    let mut w = BufWriter::new(File::create(path)?);
    let n = m.n_atoms as usize;
    let step = if n > 5000 { 5usize } else { 1usize };
    let last_idx = m.frames.len().saturating_sub(1);
    for (fi, fr) in m.frames.iter().enumerate() {
        if fi % step != 0 && fi != last_idx {
            continue;
        }
        writeln!(w, "{n}")?;
        writeln!(
            w,
            "Lattice=\"{:.4} 0 0 0 {:.4} 0 0 0 {:.4}\" Properties=species:S:1:pos:R:3:event_state:I:1 Time_fs={:.3} Temp_K={:.2}",
            m.lx,
            m.ly,
            m.lz + 12.0,
            fr.t_fs,
            fr.temp_k
        )?;
        for i in 0..n {
            let sp = Species::from_u8(m.species[i]).symbol();
            let o = i * 3;
            let st = fr.states.get(i).copied().unwrap_or(0);
            writeln!(
                w,
                "{} {:.4} {:.4} {:.4} {}",
                sp,
                fr.pos_xyz[o],
                fr.pos_xyz[o + 1],
                fr.pos_xyz[o + 2],
                st
            )?;
        }
    }
    w.flush()?;
    Ok(())
}

fn base64_encode(data: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(LUT[((triple >> 18) & 63) as usize] as char);
        out.push(LUT[((triple >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            LUT[((triple >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            LUT[(triple & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Generates the self-contained 60-FPS WebGL2 3D Atomistic Studio (`viewer.html`)
/// with full per-atom event states, 3D chemical bond lines & interactive guide table.
pub fn write_viewer_html(m: &MovieData, path: &str) -> Res {
    let n_orig = m.n_atoms as usize;
    let sub_orig = m.substrate_atoms as usize;
    let inv_s = m.pos_inv_scale.max(0.004);
    let q_scale = 1.0 / inv_s;

    // For large thick crystals (>5,000 atoms), build a silky 60-FPS WebGL2 Cascade ROI:
    // keeps 100% of ions + 100% of atoms that ever recoil/bond/sputter + strided crystal lattice backdrop.
    let (sel_indices, new_sub_atoms): (Vec<usize>, usize) = if n_orig > 5000 {
        let mut ever_active = vec![false; n_orig];
        for fr in &m.frames {
            for (idx, &st) in fr.states.iter().enumerate() {
                if st != 0 {
                    ever_active[idx] = true;
                }
            }
            if fr.bonded_idx >= 0 && (fr.bonded_idx as usize) < n_orig {
                ever_active[fr.bonded_idx as usize] = true;
            }
        }
        let stride = (sub_orig / 2400).max(2);
        let mut chosen = Vec::with_capacity(3800);
        for i in 0..sub_orig {
            if ever_active[i] || i % stride == 0 {
                chosen.push(i);
            }
        }
        let new_sub = chosen.len();
        for i in sub_orig..n_orig {
            chosen.push(i);
        }
        (chosen, new_sub)
    } else {
        ((0..n_orig).collect(), sub_orig)
    };

    let mut old_to_new = vec![-1i32; n_orig];
    for (new_i, &old_i) in sel_indices.iter().enumerate() {
        old_to_new[old_i] = new_i as i32;
    }
    let sel_species: Vec<u8> = sel_indices.iter().map(|&i| m.species[i]).collect();

    let mut json = String::with_capacity(m.frames.len() * sel_indices.len() * 10);
    json.push_str(&format!(
        "{{\"n_atoms\":{},\"substrate_atoms\":{},\"lx\":{:.3},\"ly\":{:.3},\"lz\":{:.3},\"voltage_kv\":{:.2},\"angle_deg\":{:.2},\"target_temp_k\":{:.1},\"dt_frame_fs\":{:.3},\"pos_inv_scale\":{:.6},\"species_b64\":\"{}\",\"frames\":[",
        sel_indices.len(),
        new_sub_atoms,
        m.lx,
        m.ly,
        m.lz,
        m.voltage_kv,
        m.angle_deg,
        m.target_temp_k,
        m.dt_frame_fs,
        inv_s,
        base64_encode(&sel_species)
    ));
    for (i, fr) in m.frames.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let mut bytes = Vec::with_capacity(sel_indices.len() * 6);
        let mut st_sel = Vec::with_capacity(sel_indices.len());
        for &old_i in &sel_indices {
            let o = old_i * 3;
            for c in [fr.pos_xyz[o], fr.pos_xyz[o + 1], fr.pos_xyz[o + 2]] {
                let q = (c * q_scale).clamp(-32767.0, 32767.0).round() as i16;
                bytes.extend_from_slice(&q.to_le_bytes());
            }
            st_sel.push(fr.states.get(old_i).copied().unwrap_or(0));
        }
        let remapped_bonded = if fr.bonded_idx >= 0 && (fr.bonded_idx as usize) < n_orig {
            old_to_new[fr.bonded_idx as usize]
        } else {
            -1
        };
        json.push_str(&format!(
            "{{\"t_fs\":{:.3},\"temp_k\":{:.1},\"depth_a\":{:.3},\"e_ev\":{:.1},\"outcome\":{},\"bonded\":{},\"bonded_sp\":{},\"recoil\":{},\"bonded_cnt\":{},\"sput_cnt\":{},\"pos_b64\":\"{}\",\"state_b64\":\"{}\"}}",
            fr.t_fs,
            fr.temp_k,
            fr.ion_depth_a,
            fr.ion_energy_ev,
            fr.ion_outcome,
            remapped_bonded,
            fr.bonded_species,
            fr.recoil_count,
            fr.bonded_count,
            fr.sputtered_count,
            base64_encode(&bytes),
            base64_encode(&st_sel)
        ));
    }
    json.push_str("]}");

    let page = include_str!("../assets/viewer.html").replace("__DATA__", &json);
    std::fs::write(path, page)?;
    Ok(())
}

// =============================================================================
// ANTI-ALIASED TRUETYPE TEXT RENDERER (`ab_glyph` + Embedded `DejaVuSans.ttf`)
// =============================================================================

fn draw_ttf_text(
    rgb: &mut [u8],
    font: &FontRef<'_>,
    x0: f32,
    y_top: f32,
    px_size: f32,
    text: &str,
    col: [u8; 3],
) {
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let baseline = y_top + scaled.ascent();
    let mut caret_x = x0;
    let mut prev_id = None;

    for ch in text.chars() {
        let gid = scaled.glyph_id(ch);
        if let Some(prev) = prev_id {
            caret_x += scaled.kern(prev, gid);
        }
        let glyph = gid.with_scale_and_position(scale, point(caret_x, baseline));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            let bx = bounds.min.x.floor() as i32;
            let by = bounds.min.y.floor() as i32;
            outlined.draw(|gx, gy, cov| {
                let a = cov.clamp(0.0, 1.0);
                if a <= 0.01 {
                    return;
                }
                let px = bx + gx as i32;
                let py = by + gy as i32;
                if px >= 0 && px < HD_W as i32 && py >= 0 && py < HD_H as i32 {
                    let o = (py as usize * HD_W + px as usize) * 3;
                    let inv = 1.0 - a;
                    rgb[o] = (rgb[o] as f32 * inv + col[0] as f32 * a).round() as u8;
                    rgb[o + 1] = (rgb[o + 1] as f32 * inv + col[1] as f32 * a).round() as u8;
                    rgb[o + 2] = (rgb[o + 2] as f32 * inv + col[2] as f32 * a).round() as u8;
                }
            });
        }
        caret_x += scaled.h_advance(gid);
        prev_id = Some(gid);
    }
}

// =============================================================================
// PURE-RUST HD 1280x720 3D STUDIO RENDERER + SCIENTIFIC COLOR LEGEND SIDEBAR
// =============================================================================

struct AtomStudio3D<'a> {
    font: FontRef<'a>,
    cos_a: f32,
    sin_a: f32,
    sin_p: f32,
    cos_p: f32,
    scale_px: f32,
    origin_x: f32,
    origin_y: f32,
    cx: f32,
    cy: f32,
    cz: f32,
    max_depth: f32,
    min_depth: f32,
    max_temp: f32,
    max_energy: f32,
    t_max: f32,
    bg_template: Vec<u8>,
}

impl<'a> AtomStudio3D<'a> {
    fn new(m: &MovieData) -> Res<Self> {
        let font = FontRef::try_from_slice(EMBEDDED_FONT)
            .map_err(|e| format!("failed to load embedded DejaVuSans.ttf: {e}"))?;

        let yaw = -32.0_f32.to_radians();
        let pitch = 23.0_f32.to_radians();
        let (cos_a, sin_a) = (yaw.cos(), yaw.sin());
        let (sin_p, cos_p) = (pitch.sin(), pitch.cos());

        let cx = 0.5 * m.lx;
        let cy = 0.5 * m.ly;
        let cz = 0.5 * m.lz;
        let max_span = (m.lx.hypot(m.ly)).max(m.lz + 10.0).max(10.0);
        let scale_px = ((VIEW_H as f32 * 0.78) / max_span).clamp(4.0, 17.5);
        let origin_x = (VIEW_W as f32) * 0.50;
        let origin_y = (VIEW_H as f32) * 0.55;

        let mut max_depth = 10.0_f32;
        let mut min_depth = -6.0_f32;
        let mut max_temp = 520.0_f32;
        let mut max_energy = 100.0_f32;
        for fr in &m.frames {
            max_depth = max_depth.max(fr.ion_depth_a + 2.0);
            min_depth = min_depth.min(fr.ion_depth_a - 1.0);
            max_temp = max_temp.max(fr.temp_k + 20.0);
            max_energy = max_energy.max(fr.ion_energy_ev);
        }
        let t_max = m.frames.last().map(|f| f.t_fs).unwrap_or(100.0).max(1.0);

        let mut bg_template = vec![0u8; HD_W * HD_H * 3];
        for py in 0..HD_H {
            for px in 0..HD_W {
                let o = (py * HD_W + px) * 3;
                if py < VIEW_H && px < VIEW_W {
                    let dx = (px as f32 / VIEW_W as f32 - 0.5) * 1.5;
                    let dy = (py as f32 / VIEW_H as f32 - 0.45) * 1.3;
                    let g = (1.0 - 0.58 * (dx * dx + dy * dy).min(1.5)).clamp(0.0, 1.0);
                    bg_template[o] = (7.0 + 12.0 * g) as u8;
                    bg_template[o + 1] = (11.0 + 18.0 * g) as u8;
                    bg_template[o + 2] = (20.0 + 30.0 * g) as u8;
                } else if px == VIEW_W && py < VIEW_H {
                    bg_template[o] = 48;
                    bg_template[o + 1] = 86;
                    bg_template[o + 2] = 132;
                } else if py == VIEW_H {
                    bg_template[o] = 56;
                    bg_template[o + 1] = 104;
                    bg_template[o + 2] = 158;
                } else {
                    bg_template[o] = 11;
                    bg_template[o + 1] = 16;
                    bg_template[o + 2] = 28;
                }
            }
        }

        Ok(Self {
            font,
            cos_a,
            sin_a,
            sin_p,
            cos_p,
            scale_px,
            origin_x,
            origin_y,
            cx,
            cy,
            cz,
            max_depth,
            min_depth,
            max_temp,
            max_energy,
            t_max,
            bg_template,
        })
    }

    #[inline]
    fn project(&self, x: f32, y: f32, z: f32) -> (i32, i32, f32) {
        self.project_custom(x, y, z, self.cx, self.cy, self.cz, self.scale_px, self.origin_x, self.origin_y)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn project_custom(
        &self,
        x: f32,
        y: f32,
        z: f32,
        cx: f32,
        cy: f32,
        cz: f32,
        scale_px: f32,
        origin_x: f32,
        origin_y: f32,
    ) -> (i32, i32, f32) {
        let rx = x - cx;
        let ry = y - cy;
        let rz = z - cz;
        let u = rx * self.cos_a - ry * self.sin_a;
        let depth = rx * self.sin_a + ry * self.cos_a;
        let v = rz * self.cos_p - depth * self.sin_p;
        let sx = (origin_x + u * scale_px).round() as i32;
        let sy = (origin_y - v * scale_px).round() as i32;
        (sx, sy, depth)
    }

    fn render_frame(&self, m: &MovieData, frame_idx: usize, rgb: &mut [u8]) {
        rgb.copy_from_slice(&self.bg_template);
        let fr = &m.frames[frame_idx];
        let n = m.n_atoms as usize;
        let ion_idx = m.substrate_atoms as usize;
        let thick_mode = m.lz > 2.2 * m.lx || m.substrate_atoms > 4000;

        if thick_mode {
            self.render_thick_dual_cutaway(m, frame_idx, rgb);
        } else {
            // Standard compact 3D view (e.g. 1440-atom crystal)
            let corners = [
                (0.0, 0.0, 0.0), (m.lx, 0.0, 0.0), (m.lx, m.ly, 0.0), (0.0, m.ly, 0.0),
                (0.0, 0.0, m.lz), (m.lx, 0.0, m.lz), (m.lx, m.ly, m.lz), (0.0, m.ly, m.lz),
            ];
            let pc: Vec<(i32, i32)> = corners.iter().map(|&(x, y, z)| {
                let (sx, sy, _) = self.project(x, y, z);
                (sx, sy)
            }).collect();
            let edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ];
            for &(a, b) in &edges {
                draw_line_clip(rgb, pc[a].0, pc[a].1, pc[b].0, pc[b].1, [44, 68, 102], VIEW_W, VIEW_H);
            }

            let mut items: Vec<(f32, i32, i32, u8, u8, usize)> = Vec::with_capacity(n);
            for i in 0..n {
                let o = i * 3;
                let (sx, sy, depth) = self.project(fr.pos_xyz[o], fr.pos_xyz[o + 1], fr.pos_xyz[o + 2]);
                let st = fr.states.get(i).copied().unwrap_or(0);
                items.push((depth, sx, sy, m.species[i], st, i));
            }
            items.sort_by(|a, b| a.0.total_cmp(&b.0));

            for &(_, sx, sy, sp_u8, st, idx) in &items {
                let sp = Species::from_u8(sp_u8);
                let col = color_for_atom_state(sp, st);
                // 100% true 1:1 physical atomic radius in Angstroms * scale_px (Fe 1.26, Cr 1.28, Ni 1.24, N 0.71 A)
                let rad = (sp.atomic_radius_a() as f32 * self.scale_px).round().clamp(2.0, 24.0) as i32;
                draw_shaded_sphere_clip(rgb, sx, sy, rad, col, VIEW_W, VIEW_H);
                if idx >= ion_idx {
                    add_halo_clip(rgb, sx, sy, rad * 3, [col[0] / 3, col[1] / 3, col[2] / 3], VIEW_W, VIEW_H);
                } else if st == 1 {
                    add_halo_clip(rgb, sx, sy, rad * 2, [45, 22, 0], VIEW_W, VIEW_H);
                } else if st == 2 {
                    add_halo_clip(rgb, sx, sy, rad * 2 + 2, [0, 58, 50], VIEW_W, VIEW_H);
                } else if st == 3 {
                    add_halo_clip(rgb, sx, sy, rad * 2 + 2, [58, 16, 64], VIEW_W, VIEW_H);
                }
            }

            if ion_idx < n && fr.bonded_idx >= 0 && (fr.bonded_idx as usize) < ion_idx {
                let bi = fr.bonded_idx as usize;
                let (ix, iy, _) = self.project(fr.pos_xyz[ion_idx * 3], fr.pos_xyz[ion_idx * 3 + 1], fr.pos_xyz[ion_idx * 3 + 2]);
                let (bx, by, _) = self.project(fr.pos_xyz[bi * 3], fr.pos_xyz[bi * 3 + 1], fr.pos_xyz[bi * 3 + 2]);
                for off in -1..=1 {
                    draw_line_clip(rgb, ix + off, iy, bx + off, by, COL_BONDED, VIEW_W, VIEW_H);
                    draw_line_clip(rgb, ix, iy + off, bx, by + off, COL_BONDED, VIEW_W, VIEW_H);
                }
            }

            if ion_idx < n && frame_idx >= 1 {
                let mut prev_pt: Option<(i32, i32)> = None;
                for f in &m.frames[..=frame_idx] {
                    let o = ion_idx * 3;
                    let (sx, sy, _) = self.project(f.pos_xyz[o], f.pos_xyz[o + 1], f.pos_xyz[o + 2]);
                    let st = f.states.get(ion_idx).copied().unwrap_or(4);
                    let tcol = color_for_atom_state(Species::N, st);
                    if let Some((px, py)) = prev_pt && (sx - px).abs() < 110 && (sy - py).abs() < 110 {
                        draw_line_clip(rgb, px, py, sx, sy, tcol, VIEW_W, VIEW_H);
                        draw_line_clip(rgb, px, py + 1, sx, sy + 1, tcol, VIEW_W, VIEW_H);
                    }
                    prev_pt = Some((sx, sy));
                }
            }
        }

        // 5. Render top title overlay, right Scientific Color Legend Table, and bottom HUD/Oscilloscope
        self.draw_viewport_header(m, fr, rgb);
        self.draw_legend_sidebar(m, fr, rgb);
        self.draw_bottom_hud_and_scope(m, frame_idx, rgb);
    }

    /// 3-Column Multi-Angle & Multi-Zoom Thick-Crystal Cutaway Renderer (for 10x10x115 = 46,000 atoms):
    /// - Col 1 (x=0..174):   Full-Depth 0..41.3 nm Side Overview + live ion trail & cyan zoom bracket
    /// - Col 2 (x=176..636): Close-Up 3D Cutaway Tracking Camera (Isometric, 1:1 True Radii + 10 A scale bar)
    /// - Col 3 (x=638..944): Macro Top-Down [001] Channeling Zoom centered on the live N+ ion (1:1 True Radii)
    fn render_thick_dual_cutaway(&self, m: &MovieData, frame_idx: usize, rgb: &mut [u8]) {
        let fr = &m.frames[frame_idx];
        let n = m.n_atoms as usize;
        let ion_idx = m.substrate_atoms as usize;
        let (ion_x, ion_y, ion_z) = if ion_idx < n {
            (fr.pos_xyz[ion_idx * 3], fr.pos_xyz[ion_idx * 3 + 1], fr.pos_xyz[ion_idx * 3 + 2])
        } else {
            (0.5 * m.lx, 0.5 * m.ly, m.lz)
        };

        let split_x1 = 176usize;
        let split_x2 = 638usize;

        // --- A. Col 2: Close-Up 3D Cutaway Camera tracking live ion Z window (x=176..638) ---
        let half_win_z = 28.0_f32;
        let cam_z = ion_z.clamp(half_win_z * 0.8, (m.lz - half_win_z * 0.6).max(half_win_z));
        let zoom_scale = 7.4_f32;
        let zoom_ox = split_x1 as f32 + 0.50 * (split_x2 - split_x1) as f32;
        let zoom_oy = VIEW_H as f32 * 0.55;

        let z_lo = (cam_z - half_win_z).max(0.0);
        let z_hi = (cam_z + half_win_z).min(m.lz);
        let slice_corners = [
            (0.0, 0.0, z_lo), (m.lx, 0.0, z_lo), (m.lx, m.ly, z_lo), (0.0, m.ly, z_lo),
            (0.0, 0.0, z_hi), (m.lx, 0.0, z_hi), (m.lx, m.ly, z_hi), (0.0, m.ly, z_hi),
        ];
        let spc: Vec<(i32, i32)> = slice_corners
            .iter()
            .map(|&(x, y, z)| {
                let (sx, sy, _) = self.project_custom(x, y, z, 0.5 * m.lx, 0.5 * m.ly, cam_z, zoom_scale, zoom_ox, zoom_oy);
                (sx, sy)
            })
            .collect();
        let edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        for (ei, &(a, b)) in edges.iter().enumerate() {
            let col = if ei >= 4 && ei < 8 && (z_hi - m.lz).abs() < 0.5 {
                [64, 148, 220]
            } else {
                [42, 66, 98]
            };
            draw_line_clip(rgb, spc[a].0, spc[a].1, spc[b].0, spc[b].1, col, split_x2, VIEW_H);
        }

        let mut items: Vec<(f32, i32, i32, u8, u8, usize)> = Vec::with_capacity(4200);
        for i in 0..n {
            let o = i * 3;
            let px = fr.pos_xyz[o];
            let py = fr.pos_xyz[o + 1];
            let pz = fr.pos_xyz[o + 2];
            let st = fr.states.get(i).copied().unwrap_or(0);
            let is_event = i >= ion_idx || st != 0;
            if !is_event {
                if (pz - cam_z).abs() > half_win_z + 2.0 {
                    continue;
                }
                let rel_depth = (px - ion_x) * self.sin_a + (py - ion_y) * self.cos_a;
                if rel_depth > 1.35 {
                    continue;
                }
            } else if (pz - cam_z).abs() > half_win_z + 18.0 {
                continue;
            }
            let (sx, sy, depth) = self.project_custom(px, py, pz, 0.5 * m.lx, 0.5 * m.ly, cam_z, zoom_scale, zoom_ox, zoom_oy);
            if sx >= split_x1 as i32 - 12 && sx < split_x2 as i32 + 12 && sy >= -12 && sy < VIEW_H as i32 + 12 {
                items.push((depth, sx, sy, m.species[i], st, i));
            }
        }
        items.sort_by(|a, b| a.0.total_cmp(&b.0));

        for &(_, sx, sy, sp_u8, st, idx) in &items {
            let sp = Species::from_u8(sp_u8);
            let raw_col = color_for_atom_state(sp, st);
            let col = if idx < ion_idx && st == 0 {
                [(raw_col[0] as u16 * 76 / 100) as u8, (raw_col[1] as u16 * 76 / 100) as u8, (raw_col[2] as u16 * 82 / 100) as u8]
            } else {
                raw_col
            };
            let rad = (sp.atomic_radius_a() as f32 * zoom_scale).round().clamp(3.0, 22.0) as i32;
            draw_shaded_sphere_clip(rgb, sx, sy, rad, col, split_x2, VIEW_H);
            if idx >= ion_idx {
                add_halo_clip(rgb, sx, sy, rad * 3, [col[0] / 3, col[1] / 3, col[2] / 3], split_x2, VIEW_H);
            } else if st == 1 {
                add_halo_clip(rgb, sx, sy, rad * 2, [52, 26, 0], split_x2, VIEW_H);
            } else if st == 2 {
                add_halo_clip(rgb, sx, sy, rad * 2 + 2, [0, 64, 54], split_x2, VIEW_H);
            } else if st == 3 {
                add_halo_clip(rgb, sx, sy, rad * 2 + 2, [64, 18, 70], split_x2, VIEW_H);
            }
        }

        if ion_idx < n && fr.bonded_idx >= 0 && (fr.bonded_idx as usize) < ion_idx {
            let bi = fr.bonded_idx as usize;
            let (ix, iy, _) = self.project_custom(ion_x, ion_y, ion_z, 0.5 * m.lx, 0.5 * m.ly, cam_z, zoom_scale, zoom_ox, zoom_oy);
            let (bx, by, _) = self.project_custom(
                fr.pos_xyz[bi * 3], fr.pos_xyz[bi * 3 + 1], fr.pos_xyz[bi * 3 + 2],
                0.5 * m.lx, 0.5 * m.ly, cam_z, zoom_scale, zoom_ox, zoom_oy,
            );
            if (bx - ix).abs() < 90 && (by - iy).abs() < 90 {
                for off in -1..=1 {
                    draw_line_clip(rgb, ix + off, iy, bx + off, by, COL_BONDED, split_x2, VIEW_H);
                    draw_line_clip(rgb, ix, iy + off, bx, by + off, COL_BONDED, split_x2, VIEW_H);
                }
            }
        }

        if ion_idx < n && frame_idx >= 1 {
            let mut prev_pt: Option<(i32, i32)> = None;
            for f in &m.frames[..=frame_idx] {
                let o = ion_idx * 3;
                let (sx, sy, _) = self.project_custom(
                    f.pos_xyz[o], f.pos_xyz[o + 1], f.pos_xyz[o + 2],
                    0.5 * m.lx, 0.5 * m.ly, cam_z, zoom_scale, zoom_ox, zoom_oy,
                );
                let st = f.states.get(ion_idx).copied().unwrap_or(4);
                let tcol = color_for_atom_state(Species::N, st);
                if let Some((px, py)) = prev_pt && sx >= split_x1 as i32 && px >= split_x1 as i32 && sx < split_x2 as i32 && px < split_x2 as i32 && (sx - px).abs() < 120 && (sy - py).abs() < 120 {
                    draw_line_clip(rgb, px, py, sx, sy, tcol, split_x2, VIEW_H);
                    draw_line_clip(rgb, px, py + 1, sx, sy + 1, tcol, split_x2, VIEW_H);
                }
                prev_pt = Some((sx, sy));
            }
        }

        // --- B. Col 3: Macro Top-Down [001] Channeling Zoom centered on N+ (x=638..VIEW_W) ---
        fill_rect(rgb, split_x2, 62, VIEW_W - 1, VIEW_H - 1, [8, 13, 24]);
        fill_rect(rgb, split_x2, 62, split_x2 + 1, VIEW_H - 1, [48, 84, 128]);
        let top_ox = split_x2 as f32 + 0.50 * (VIEW_W - split_x2) as f32;
        let top_oy = 62.0 + 0.52 * (VIEW_H - 62) as f32;
        let top_scale = 15.5_f32; // True 1:1 Macro Zoom (~19.5 px Fe radius, 11 px N+ radius!)
        // Clamp reference Z plane into the crystal so Macro Top Zoom ALWAYS shows the nearest [001] atomic grid
        // instead of an empty black void when the ion is above the top surface or exiting the bottom!
        let top_ref_z = ion_z.clamp(2.5, (m.lz - 2.5).max(2.5));
        let mut top_items: Vec<(f32, i32, i32, u8, u8, usize)> = Vec::with_capacity(600);
        for i in 0..n {
            let o = i * 3;
            let px = fr.pos_xyz[o];
            let py = fr.pos_xyz[o + 1];
            let pz = fr.pos_xyz[o + 2];
            let st = fr.states.get(i).copied().unwrap_or(0);
            // Show crisp 7.2 A horizontal atomic slab around `top_ref_z`!
            let dz_ref = pz - top_ref_z;
            if i < ion_idx && st == 0 && (dz_ref < -4.4 || dz_ref > 2.8) {
                continue;
            }
            if i < ion_idx && st != 0 && dz_ref.abs() > 14.0 {
                continue;
            }
            let mut dx = px - ion_x;
            let mut dy = py - ion_y;
            if dx > 0.5 * m.lx { dx -= m.lx; } else if dx < -0.5 * m.lx { dx += m.lx; }
            if dy > 0.5 * m.ly { dy -= m.ly; } else if dy < -0.5 * m.ly { dy += m.ly; }
            let sx = (top_ox + dx * top_scale).round() as i32;
            let sy = (top_oy - dy * top_scale).round() as i32;
            if sx >= split_x2 as i32 + 4 && sx < VIEW_W as i32 - 4 && sy >= 92 && sy < VIEW_H as i32 - 4 {
                top_items.push((pz, sx, sy, m.species[i], st, i));
            }
        }
        top_items.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, sx, sy, sp_u8, st, idx) in &top_items {
            let sp = Species::from_u8(sp_u8);
            let col = color_for_atom_state(sp, st);
            let rad = (sp.atomic_radius_a() as f32 * top_scale).round().clamp(4.0, 24.0) as i32;
            draw_shaded_sphere_clip(rgb, sx, sy, rad, col, VIEW_W, VIEW_H);
            if idx >= ion_idx {
                add_halo_clip(rgb, sx, sy, rad * 2 + 4, [col[0] / 3, col[1] / 3, col[2] / 3], VIEW_W, VIEW_H);
            } else if st == 2 {
                add_halo_clip(rgb, sx, sy, rad * 2, [0, 64, 54], VIEW_W, VIEW_H);
            }
        }
        fill_rect(rgb, split_x2 + 2, 62, VIEW_W - 2, 87, [8, 13, 24]);
        draw_ttf_text(
            rgb,
            &self.font,
            (split_x2 + 12) as f32,
            68.0,
            12.5,
            "MACRO 2x TOP [001] ZOOM (1:1)",
            COL_ION_TRAP,
        );
        // Exact 5.0 A (0.5 nm) scale bar in Macro Top-Down Column 3
        let msb_len = (5.0 * top_scale).round() as usize;
        let msb_x1 = VIEW_W - 14;
        let msb_x0 = msb_x1 - msb_len;
        let msb_y = VIEW_H - 18;
        fill_rect(rgb, msb_x0 - 6, msb_y - 22, msb_x1 + 6, VIEW_H - 6, [9, 14, 25]);
        draw_border(rgb, msb_x0 - 6, msb_y - 22, msb_x1 + 6, VIEW_H - 6, [56, 88, 128]);
        fill_rect(rgb, msb_x0, msb_y, msb_x1, msb_y + 2, [235, 244, 255]);
        draw_ttf_text(rgb, &self.font, (msb_x0 + 4) as f32, (msb_y - 18) as f32, 11.5, "5.0 A", [220, 234, 250]);

        // --- C. Col 1: Full-Depth Overview Column (0.0 .. lz/10 nm) with Zoom Bracket ---
        fill_rect(rgb, 0, 62, split_x1, VIEW_H - 1, [9, 14, 25]);
        fill_rect(rgb, split_x1, 62, split_x1 + 1, VIEW_H - 1, [48, 84, 128]);
        draw_ttf_text(
            rgb,
            &self.font,
            10.0,
            68.0,
            12.5,
            &format!("FULL DEPTH ({:.1} nm)", m.lz * 0.1),
            [116, 208, 255],
        );

        let col_x0 = 56i32;
        let col_x1 = 162i32;
        let col_y0 = 96i32;
        let col_y1 = VIEW_H as i32 - 20;
        let col_w = (col_x1 - col_x0) as f32;
        let col_h = (col_y1 - col_y0) as f32;
        let z_top_view = m.lz + 12.0;
        let z_bot_view = -6.0_f32;
        let z_to_y = |z: f32| -> i32 {
            (col_y0 as f32 + ((z_top_view - z) / (z_top_view - z_bot_view)).clamp(0.0, 1.0) * col_h).round() as i32
        };

        let sy_surf = z_to_y(m.lz).clamp(col_y0, col_y1) as usize;
        let sy_bot = z_to_y(0.0).clamp(col_y0, col_y1) as usize;
        fill_rect(rgb, col_x0 as usize, sy_surf, col_x1 as usize, sy_bot, [18, 30, 48]);
        draw_border(rgb, col_x0 as usize, sy_surf, col_x1 as usize, sy_bot, [62, 112, 168]);

        let max_nm = (m.lz * 0.1).floor() as i32;
        for d_nm in (0..=max_nm).step_by(10) {
            let z_tick = m.lz - (d_nm as f32) * 10.0;
            let ty = z_to_y(z_tick);
            draw_line_clip(rgb, col_x0 - 4, ty, col_x1, ty, [38, 60, 92], split_x1, VIEW_H);
            draw_ttf_text(rgb, &self.font, 8.0, (ty - 7) as f32, 11.5, &format!("{d_nm:2}nm"), [148, 172, 204]);
        }

        for i in 0..ion_idx {
            let st = fr.states.get(i).copied().unwrap_or(0);
            if st != 0 {
                let o = i * 3;
                let ox = col_x0 + ((fr.pos_xyz[o] / m.lx).clamp(0.0, 1.0) * col_w) as i32;
                let oy = z_to_y(fr.pos_xyz[o + 2]);
                let col = color_for_atom_state(Species::from_u8(m.species[i]), st);
                draw_shaded_sphere_clip(rgb, ox, oy, 2, col, split_x1, VIEW_H);
            }
        }

        if ion_idx < n {
            let mut prev_o: Option<(i32, i32)> = None;
            for f in &m.frames[..=frame_idx] {
                let o = ion_idx * 3;
                let ox = col_x0 + ((f.pos_xyz[o] / m.lx).clamp(0.0, 1.0) * col_w) as i32;
                let oy = z_to_y(f.pos_xyz[o + 2]);
                let st = f.states.get(ion_idx).copied().unwrap_or(4);
                let col = color_for_atom_state(Species::N, st);
                if let Some((px, py)) = prev_o && (ox - px).abs() < 60 {
                    draw_line_clip(rgb, px, py, ox, oy, col, split_x1, VIEW_H);
                }
                prev_o = Some((ox, oy));
            }
            let cur_ox = col_x0 + ((ion_x / m.lx).clamp(0.0, 1.0) * col_w) as i32;
            let cur_oy = z_to_y(ion_z);
            let ist = fr.states.get(ion_idx).copied().unwrap_or(4);
            draw_shaded_sphere_clip(rgb, cur_ox, cur_oy, 4, color_for_atom_state(Species::N, ist), split_x1, VIEW_H);
        }

        let by0 = z_to_y(z_hi).clamp(col_y0, col_y1) as usize;
        let by1 = z_to_y(z_lo).clamp(col_y0, col_y1) as usize;
        draw_border(rgb, (col_x0 - 3) as usize, by0, (col_x1 + 3) as usize, by1, COL_BONDED);

        // Col 2 header (clean dark backing strip so crystal never overlaps label!) & exact 10.0 A scale bar
        fill_rect(rgb, split_x1 + 2, 62, split_x2 - 2, 87, [8, 13, 24]);
        draw_ttf_text(
            rgb,
            &self.font,
            (split_x1 + 12) as f32,
            68.0,
            12.5,
            &format!("3D X-RAY CUTAWAY 1:1 ({:.1}..{:.1} nm)", ((m.lz - z_hi).max(0.0)) * 0.1, ((m.lz - z_lo).max(0.0)) * 0.1),
            COL_BONDED,
        );
        let sb_len = (10.0 * zoom_scale).round() as usize;
        let sb_x1 = split_x2 - 14;
        let sb_x0 = sb_x1 - sb_len;
        let sb_y = VIEW_H - 18;
        fill_rect(rgb, sb_x0 - 6, sb_y - 22, sb_x1 + 6, VIEW_H - 6, [9, 14, 25]);
        draw_border(rgb, sb_x0 - 6, sb_y - 22, sb_x1 + 6, VIEW_H - 6, [56, 88, 128]);
        fill_rect(rgb, sb_x0, sb_y, sb_x1, sb_y + 2, [235, 244, 255]);
        draw_ttf_text(rgb, &self.font, (sb_x0 + 2) as f32, (sb_y - 18) as f32, 11.5, "10.0 A", [220, 234, 250]);
    }

    fn draw_viewport_header(&self, m: &MovieData, fr: &MovieFrame, rgb: &mut [u8]) {
        draw_ttf_text(
            rgb,
            &self.font,
            20.0,
            14.0,
            19.0,
            &format!(
                "AISI 316L Plasma Nitriding ({} Atoms, Many-Body EAM-ZBL)",
                m.substrate_atoms
            ),
            [232, 240, 252],
        );
        draw_ttf_text(
            rgb,
            &self.font,
            20.0,
            39.0,
            13.5,
            &format!(
                "Bias: -{:.1} kV | Ang: {:.2} deg | True 1:1 Radii: Fe 1.26, Cr 1.28, Ni 1.24, N 0.71 A (d_NN=2.54 A)",
                m.voltage_kv, m.angle_deg
            ),
            [148, 170, 202],
        );

        let ion_st = fr.states.get(m.substrate_atoms as usize).copied().unwrap_or(4);
        let oc = IonOutcome::from_u8(fr.ion_outcome);
        let oc_col = color_for_atom_state(Species::N, ion_st);
        draw_ttf_text(
            rgb,
            &self.font,
            (VIEW_W - 255) as f32,
            15.0,
            15.5,
            &format!("EVENT: {}", oc.label()),
            oc_col,
        );
    }

    fn draw_legend_sidebar(&self, m: &MovieData, fr: &MovieFrame, rgb: &mut [u8]) {
        let x0 = VIEW_W + 16;
        let x_txt = (VIEW_W + 40) as f32;
        let x_val = (HD_W - 76) as f32;

        draw_ttf_text(
            rgb,
            &self.font,
            x0 as f32,
            14.0,
            17.0,
            "COLOR LEGEND & EVENTS",
            [230, 240, 255],
        );
        fill_rect(rgb, x0, 38, HD_W - 16, 39, [48, 86, 132]);

        // Section 1: Base Crystal Elements
        let mut y = 48usize;
        draw_ttf_text(rgb, &self.font, x0 as f32, y as f32, 12.5, "BASE LATTICE ELEMENTS", [130, 154, 188]);
        y += 24;
        let sub_slice = &m.species[..(m.substrate_atoms as usize).min(m.species.len())];
        let n_fe = sub_slice.iter().filter(|&&s| s == Species::Fe as u8).count();
        let n_cr = sub_slice.iter().filter(|&&s| s == Species::Cr as u8).count();
        let n_ni = sub_slice.iter().filter(|&&s| s == Species::Ni as u8).count();
        let base_rows: [([u8; 3], &str, String); 3] = [
            (COL_FE, "Fe  Iron (70% FCC)", n_fe.to_string()),
            (COL_CR, "Cr  Chromium (18%)", n_cr.to_string()),
            (COL_NI, "Ni  Nickel (12%)", n_ni.to_string()),
        ];
        for (col, lbl, cnt) in base_rows {
            draw_shaded_sphere_clip(rgb, (x0 + 8) as i32, (y + 7) as i32, 7, col, HD_W, HD_H);
            draw_ttf_text(rgb, &self.font, x_txt, y as f32, 13.5, lbl, [215, 226, 242]);
            draw_ttf_text(rgb, &self.font, x_val, y as f32, 13.0, &cnt, [145, 166, 196]);
            y += 26;
        }

        // Section 2: Substrate Dynamic Physical Events
        y += 10;
        fill_rect(rgb, x0, y - 4, HD_W - 16, y - 3, [35, 52, 82]);
        draw_ttf_text(rgb, &self.font, x0 as f32, y as f32, 12.5, "SUBSTRATE ATOM EVENTS (LIVE)", [130, 154, 188]);
        y += 24;

        let bond_str = if fr.bonded_count > 0 {
            format!("{} ({})", fr.bonded_count, bonded_label(fr.bonded_species))
        } else {
            "0".to_string()
        };
        let ev_rows: [([u8; 3], &str, String, bool); 3] = [
            (COL_RECOIL, "Cascade Recoil (KE>1.5eV)", format!("{}", fr.recoil_count), fr.recoil_count > 0),
            (COL_BONDED, "Bonded Nitride (CrN/FeN)", bond_str, fr.bonded_count > 0),
            (COL_SPUT_M, "Sputtered Metal Atom", format!("{}", fr.sputtered_count), fr.sputtered_count > 0),
        ];
        for (col, lbl, val, active) in ev_rows {
            if active {
                fill_rect(rgb, x0 - 4, y - 3, HD_W - 14, y + 20, [22, 34, 56]);
            }
            draw_shaded_sphere_clip(rgb, (x0 + 8) as i32, (y + 7) as i32, 7, col, HD_W, HD_H);
            draw_ttf_text(
                rgb,
                &self.font,
                x_txt,
                y as f32,
                13.0,
                lbl,
                if active { [250, 252, 255] } else { [186, 200, 222] },
            );
            draw_ttf_text(
                rgb,
                &self.font,
                x_val - 6.0,
                y as f32,
                13.5,
                &val,
                if active { col } else { [110, 130, 160] },
            );
            y += 30;
        }

        // Section 3: Incident N+ Ion Dynamic States
        y += 10;
        fill_rect(rgb, x0, y - 4, HD_W - 16, y - 3, [35, 52, 82]);
        draw_ttf_text(rgb, &self.font, x0 as f32, y as f32, 12.5, "N+ ION PHENOMENON STATE", [130, 154, 188]);
        y += 24;

        let cur_ion_st = fr.states.get(m.substrate_atoms as usize).copied().unwrap_or(4);
        let ion_rows: [(u8, [u8; 3], &str); 5] = [
            (4, COL_ION_FLIGHT, "In-Flight (Vacuum Approach)"),
            (5, COL_ION_DIFF, "Diffusing / Channeling"),
            (6, COL_ION_TRAP, "Trapped (Nitride Formed)"),
            (7, COL_ION_REFL, "Reflected / Deviated"),
            (8, COL_ION_SPUT, "Sputter-Inducing Impact"),
        ];
        for (st_id, col, lbl) in ion_rows {
            let active = cur_ion_st == st_id;
            if active {
                fill_rect(rgb, x0 - 4, y - 3, HD_W - 14, y + 20, [24, 40, 66]);
                draw_border(rgb, x0 - 4, y - 3, HD_W - 14, y + 20, col);
            }
            draw_shaded_sphere_clip(rgb, (x0 + 8) as i32, (y + 7) as i32, 7, col, HD_W, HD_H);
            draw_ttf_text(
                rgb,
                &self.font,
                x_txt,
                y as f32,
                13.0,
                lbl,
                if active { col } else { [178, 194, 218] },
            );
            y += 28;
        }

        // Footer note inside sidebar
        y += 12;
        fill_rect(rgb, x0, y, HD_W - 16, y + 1, [35, 52, 82]);
        draw_ttf_text(
            rgb,
            &self.font,
            x0 as f32,
            (y + 10) as f32,
            12.0,
            "Cyan 3D line = Chemical Bond (CrN/FeN)",
            COL_BONDED,
        );
        draw_ttf_text(
            rgb,
            &self.font,
            x0 as f32,
            (y + 28) as f32,
            12.0,
            "Trail color = Instantaneous N+ state",
            [156, 178, 210],
        );
    }

    fn draw_bottom_hud_and_scope(&self, m: &MovieData, frame_idx: usize, rgb: &mut [u8]) {
        let fr = &m.frames[frame_idx];
        let y0 = (VIEW_H + 16) as f32;

        draw_ttf_text(rgb, &self.font, 22.0, y0, 15.5, &format!("Time:   {:7.2} fs", fr.t_fs), COL_ION_DIFF);
        draw_ttf_text(rgb, &self.font, 22.0, y0 + 28.0, 15.5, &format!("Depth:  {:7.2} A", fr.ion_depth_a), COL_ION_TRAP);
        draw_ttf_text(rgb, &self.font, 22.0, y0 + 56.0, 15.5, &format!("Ion KE: {:7.1} eV", fr.ion_energy_ev), COL_RECOIL);
        draw_ttf_text(rgb, &self.font, 22.0, y0 + 84.0, 15.5, &format!("Temp:   {:7.1} K", fr.temp_k), COL_ION_REFL);

        draw_ttf_text(
            rgb,
            &self.font,
            235.0,
            y0,
            14.5,
            &format!("Frame:  {} / {}", frame_idx + 1, m.frames.len()),
            [200, 215, 236],
        );
        draw_ttf_text(
            rgb,
            &self.font,
            235.0,
            y0 + 28.0,
            14.5,
            &format!("Recoil: {} atoms", fr.recoil_count),
            COL_RECOIL,
        );
        draw_ttf_text(
            rgb,
            &self.font,
            235.0,
            y0 + 56.0,
            14.5,
            &format!("Bond:   {}", bonded_label(fr.bonded_species)),
            COL_BONDED,
        );
        draw_ttf_text(
            rgb,
            &self.font,
            235.0,
            y0 + 84.0,
            14.5,
            &format!("Sput:   {} metal", fr.sputtered_count),
            COL_SPUT_M,
        );

        // Synchronized 3-Channel Live Oscilloscope (Depth, Temp, Ion KE)
        let sx0 = 430usize;
        let sx1 = HD_W - 18;
        let sy0 = VIEW_H + 14;
        let sy1 = HD_H - 14;
        fill_rect(rgb, sx0, sy0, sx1, sy1, [6, 10, 20]);
        draw_border(rgb, sx0, sy0, sx1, sy1, [48, 74, 112]);

        draw_ttf_text(rgb, &self.font, (sx0 + 12) as f32, (sy0 + 5) as f32, 12.5, "Depth z(t)", COL_ION_TRAP);
        draw_ttf_text(rgb, &self.font, (sx0 + 108) as f32, (sy0 + 5) as f32, 12.5, "Crystal T(t)", COL_ION_REFL);
        draw_ttf_text(rgb, &self.font, (sx0 + 216) as f32, (sy0 + 5) as f32, 12.5, "Ion KE(t)", COL_RECOIL);
        draw_ttf_text(rgb, &self.font, (sx0 + 306) as f32, (sy0 + 5) as f32, 12.5, "Surface z = 0", [130, 148, 175]);

        let sw = (sx1 - sx0) as f32;
        let plot_top = sy0 as f32 + 24.0;
        let plot_h = ((sy1 - sy0) as f32 - 30.0).max(10.0);
        let t_to_x = |t: f32| -> i32 {
            (sx0 as f32 + 8.0 + (t / self.t_max).clamp(0.0, 1.0) * (sw - 16.0)).round() as i32
        };

        let d_span = (self.max_depth - self.min_depth).max(1.0);
        let t_span = (self.max_temp - 240.0).max(50.0);
        let e_span = self.max_energy.max(10.0);

        // Surface z = 0 dashed reference line
        let y_zero = (plot_top + (1.0 - ((0.0 - self.min_depth) / d_span).clamp(0.0, 1.0)) * plot_h).round() as i32;
        for px in ((sx0 + 8)..(sx1 - 8)).step_by(10) {
            draw_line_clip(rgb, px as i32, y_zero, (px + 4).min(sx1 - 8) as i32, y_zero, [70, 90, 120], HD_W, HD_H);
        }

        for i in 1..m.frames.len() {
            let a = &m.frames[i - 1];
            let b = &m.frames[i];
            let x0 = t_to_x(a.t_fs);
            let x1 = t_to_x(b.t_fs);

            let ye0 = (plot_top + (1.0 - (a.ion_energy_ev / e_span).clamp(0.0, 1.0)) * plot_h).round() as i32;
            let ye1 = (plot_top + (1.0 - (b.ion_energy_ev / e_span).clamp(0.0, 1.0)) * plot_h).round() as i32;
            draw_line_clip(rgb, x0, ye0, x1, ye1, COL_RECOIL, HD_W, HD_H);

            let yt0 = (plot_top + (1.0 - ((a.temp_k - 240.0) / t_span).clamp(0.0, 1.0)) * plot_h).round() as i32;
            let yt1 = (plot_top + (1.0 - ((b.temp_k - 240.0) / t_span).clamp(0.0, 1.0)) * plot_h).round() as i32;
            draw_line_clip(rgb, x0, yt0, x1, yt1, COL_ION_REFL, HD_W, HD_H);

            let yd0 = (plot_top + (1.0 - ((a.ion_depth_a - self.min_depth) / d_span).clamp(0.0, 1.0)) * plot_h).round() as i32;
            let yd1 = (plot_top + (1.0 - ((b.ion_depth_a - self.min_depth) / d_span).clamp(0.0, 1.0)) * plot_h).round() as i32;
            draw_line_clip(rgb, x0, yd0, x1, yd1, COL_ION_TRAP, HD_W, HD_H);
            draw_line_clip(rgb, x0, yd0 + 1, x1, yd1 + 1, COL_ION_TRAP, HD_W, HD_H);
        }

        let cx = t_to_x(fr.t_fs);
        draw_line_clip(rgb, cx, sy0 as i32 + 2, cx, sy1 as i32 - 2, [245, 250, 255], HD_W, HD_H);
    }
}

fn draw_shaded_sphere_clip(
    rgb: &mut [u8],
    cx: i32,
    cy: i32,
    r: i32,
    base: [u8; 3],
    max_w: usize,
    max_h: usize,
) {
    let rf = r.max(1) as f32;
    let r2 = rf * rf;
    for dy in -r..=r {
        let py = cy + dy;
        if py < 0 || py >= max_h as i32 {
            continue;
        }
        for dx in -r..=r {
            let px = cx + dx;
            if px < 0 || px >= max_w as i32 {
                continue;
            }
            let d2 = (dx * dx + dy * dy) as f32;
            if d2 > r2 {
                continue;
            }
            let nx = dx as f32 / rf;
            let ny = -dy as f32 / rf;
            let nz = (1.0 - (d2 / r2)).max(0.0).sqrt();
            let diff = (0.36 + 0.64 * (0.45 * nx + 0.55 * ny + 0.70 * nz).max(0.0)).clamp(0.25, 1.15);
            let spec = (0.35 * nx + 0.45 * ny + 0.82 * nz).max(0.0).powi(16) * 145.0;
            let o = (py as usize * HD_W + px as usize) * 3;
            rgb[o] = (base[0] as f32 * diff + spec).min(255.0) as u8;
            rgb[o + 1] = (base[1] as f32 * diff + spec).min(255.0) as u8;
            rgb[o + 2] = (base[2] as f32 * diff + spec).min(255.0) as u8;
        }
    }
}

fn add_halo_clip(
    rgb: &mut [u8],
    cx: i32,
    cy: i32,
    r: i32,
    col: [u8; 3],
    max_w: usize,
    max_h: usize,
) {
    let rf = r.max(1) as f32;
    let r2 = rf * rf;
    for dy in -r..=r {
        let py = cy + dy;
        if py < 0 || py >= max_h as i32 {
            continue;
        }
        for dx in -r..=r {
            let px = cx + dx;
            if px < 0 || px >= max_w as i32 {
                continue;
            }
            let d2 = (dx * dx + dy * dy) as f32;
            if d2 > r2 {
                continue;
            }
            let w = (1.0 - (d2 / r2).sqrt()).powi(2);
            let o = (py as usize * HD_W + px as usize) * 3;
            rgb[o] = rgb[o].saturating_add((col[0] as f32 * w) as u8);
            rgb[o + 1] = rgb[o + 1].saturating_add((col[1] as f32 * w) as u8);
            rgb[o + 2] = rgb[o + 2].saturating_add((col[2] as f32 * w) as u8);
        }
    }
}

fn fill_rect(rgb: &mut [u8], x0: usize, y0: usize, x1: usize, y1: usize, col: [u8; 3]) {
    for py in y0..=y1.min(HD_H - 1) {
        let row = py * HD_W;
        for px in x0..=x1.min(HD_W - 1) {
            let o = (row + px) * 3;
            rgb[o] = col[0];
            rgb[o + 1] = col[1];
            rgb[o + 2] = col[2];
        }
    }
}

fn draw_border(rgb: &mut [u8], x0: usize, y0: usize, x1: usize, y1: usize, col: [u8; 3]) {
    for px in x0..=x1.min(HD_W - 1) {
        for py in [y0, y1] {
            if py < HD_H {
                let o = (py * HD_W + px) * 3;
                rgb[o] = col[0];
                rgb[o + 1] = col[1];
                rgb[o + 2] = col[2];
            }
        }
    }
    for py in y0..=y1.min(HD_H - 1) {
        for px in [x0, x1] {
            if px < HD_W {
                let o = (py * HD_W + px) * 3;
                rgb[o] = col[0];
                rgb[o + 1] = col[1];
                rgb[o + 2] = col[2];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_line_clip(
    rgb: &mut [u8],
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    col: [u8; 3],
    max_w: usize,
    max_h: usize,
) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        if x0 >= 0 && x0 < max_w as i32 && y0 >= 0 && y0 < max_h as i32 {
            let o = (y0 as usize * HD_W + x0 as usize) * 3;
            rgb[o] = col[0];
            rgb[o + 1] = col[1];
            rgb[o + 2] = col[2];
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

/// Computes the active frame span so videos don't sit frozen after a channeling ion exits the bottom slab.
/// Keeps every frame while the ion has KE > 1.0 eV or recoils/sputtering are active, plus an 18-frame (0.6 s) hold.
fn active_frame_count(m: &MovieData) -> usize {
    let n = m.frames.len();
    if n <= 36 {
        return n;
    }
    let mut last_active = 0usize;
    for (i, fr) in m.frames.iter().enumerate() {
        if fr.ion_energy_ev > 1.0 || fr.recoil_count > 0 || fr.sputtered_count > 0 {
            last_active = i;
        }
    }
    (last_active + 19).clamp(36.min(n), n)
}

pub fn write_gif(m: &MovieData, path: &str) -> Res {
    if m.frames.is_empty() {
        return Ok(());
    }
    let gw = 640usize;
    let gh = 360usize;
    let mut pal = Vec::with_capacity(216 * 3);
    for r in 0..6 {
        for g in 0..6 {
            for b in 0..6 {
                pal.push((r * 51) as u8);
                pal.push((g * 51) as u8);
                pal.push((b * 51) as u8);
            }
        }
    }

    let file = BufWriter::new(File::create(path)?);
    let mut enc = gif::Encoder::new(file, gw as u16, gh as u16, &pal)?;
    enc.set_repeat(gif::Repeat::Infinite)?;

    let ctx = AtomStudio3D::new(m)?;
    let n_act = active_frame_count(m);
    let stride = (n_act / 80).max(1);
    let indices: Vec<usize> = (0..n_act).step_by(stride).collect();

    // Render & quantize all GIF frames in parallel across all Rayon CPU cores
    let frames_idx: Vec<Vec<u8>> = indices
        .into_par_iter()
        .map(|i| {
            let mut rgb = vec![0u8; HD_W * HD_H * 3];
            let mut idx_buf = vec![0u8; gw * gh];
            ctx.render_frame(m, i, &mut rgb);
            for y in 0..gh {
                let sy = y * 2;
                for x in 0..gw {
                    let sx = x * 2;
                    let o = (sy * HD_W + sx) * 3;
                    let r = (rgb[o] as usize * 5 + 127) / 255;
                    let g = (rgb[o + 1] as usize * 5 + 127) / 255;
                    let b = (rgb[o + 2] as usize * 5 + 127) / 255;
                    idx_buf[y * gw + x] = (r * 36 + g * 6 + b) as u8;
                }
            }
            idx_buf
        })
        .collect();

    for idx_buf in &frames_idx {
        enc.write_frame(&gif::Frame {
            delay: 5,
            dispose: gif::DisposalMethod::Keep,
            width: gw as u16,
            height: gh as u16,
            buffer: std::borrow::Cow::Borrowed(idx_buf),
            ..Default::default()
        })?;
    }
    Ok(())
}

/// Renders silky-smooth 30-FPS HD 1280x720 3D shaded MP4 with TrueType Legend & HUD via ffmpeg.
pub fn write_mp4(m: &MovieData, path: &str) -> Res<bool> {
    if m.frames.is_empty() {
        return Ok(false);
    }
    let child = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args(["-s", &format!("{HD_W}x{HD_H}"), "-r", "30", "-i", "-"])
        .args([
            "-vf",
            "format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-movflags",
            "+faststart",
            path,
        ])
        .stdin(std::process::Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };

    let ctx = AtomStudio3D::new(m)?;
    let mut pipe = child.stdin.take().ok_or("no stdin pipe to ffmpeg")?;
    let n_frames = active_frame_count(m);
    // Render 16 HD 1280x720 frames concurrently via Rayon (~44 MB chunk RAM), stream in exact order
    const CHUNK: usize = 16;
    for chunk_start in (0..n_frames).step_by(CHUNK) {
        let chunk_end = (chunk_start + CHUNK).min(n_frames);
        let rendered: Vec<Vec<u8>> = (chunk_start..chunk_end)
            .into_par_iter()
            .map(|i| {
                let mut rgb = vec![0u8; HD_W * HD_H * 3];
                ctx.render_frame(m, i, &mut rgb);
                rgb
            })
            .collect();
        for rgb in &rendered {
            pipe.write_all(rgb)?;
        }
    }
    drop(pipe);
    if !child.wait()?.success() {
        return Err("ffmpeg failed".into());
    }
    Ok(true)
}

// =============================================================================
// 4-PANEL ANIMATED ENSEMBLE DASHBOARD VIDEO (`ensemble_anim.mp4` + `.gif`)
// =============================================================================

struct EnsRow {
    t: f64,
    diff: f64,
    trap: f64,
    refl: f64,
    dev: f64,
    sput: f64,
    depth: f64,
    temp: f64,
}

fn load_ensemble_csv(path: &str) -> Res<Vec<EnsRow>> {
    let txt = std::fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for line in txt.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<f64> = line
            .split(',')
            .map(|s| s.trim().parse::<f64>().unwrap_or(0.0))
            .collect();
        if cols.len() >= 14 {
            rows.push(EnsRow {
                t: cols[0],
                diff: cols[7],
                trap: cols[8],
                refl: cols[9],
                dev: cols[10],
                sput: cols[11],
                temp: cols[12],
                depth: cols[13],
            });
        }
    }
    Ok(rows)
}

fn render_ensemble_frame(buf: &mut [u8], w: u32, h: u32, rows: &[EnsRow], t_cur: f64) -> Res {
    let t_max = rows.last().map(|r| r.t).unwrap_or(300.0).max(1.0);
    let root = BitMapBackend::with_buffer(buf, (w, h)).into_drawing_area();
    root.fill(&WHITE)?;
    let areas = root.split_evenly((2, 2));

    let c_blue = RGBColor(18, 66, 126);
    let c_teal = RGBColor(0, 148, 115);
    let c_red = RGBColor(213, 62, 24);
    let c_amber = RGBColor(225, 138, 0);
    let c_purple = RGBColor(124, 58, 202);

    // Panel 1: Hardening Outcomes (Diffuse + Trap %)
    {
        let mut ch = ChartBuilder::on(&areas[0])
            .caption(format!("Hardening Outcomes (t = {t_cur:.1} fs)"), ("sans-serif", 20))
            .margin(12)
            .x_label_area_size(34)
            .y_label_area_size(56)
            .build_cartesian_2d(0.0..t_max, 0.0_f64..105.0_f64)?;
        ch.configure_mesh()
            .x_desc("Time (fs)")
            .y_desc("Ion Share (%)")
            .light_line_style(TRANSPARENT)
            .draw()?;
        ch.draw_series(LineSeries::new(rows.iter().map(|r| (r.t, r.diff)), c_blue.mix(0.22).stroke_width(2)))?;
        ch.draw_series(LineSeries::new(rows.iter().map(|r| (r.t, r.trap)), c_teal.mix(0.22).stroke_width(2)))?;
        ch.draw_series(LineSeries::new(
            rows.iter().filter(|r| r.t <= t_cur).map(|r| (r.t, r.diff)),
            c_blue.stroke_width(3),
        ))?
        .label("Diffuse (%)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 18, y)], c_blue.stroke_width(3)));
        ch.draw_series(LineSeries::new(
            rows.iter().filter(|r| r.t <= t_cur).map(|r| (r.t, r.trap)),
            c_teal.stroke_width(3),
        ))?
        .label("Trap / Nitride (%)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 18, y)], c_teal.stroke_width(3)));
        ch.draw_series(LineSeries::new(vec![(t_cur, 0.0), (t_cur, 105.0)], BLACK.stroke_width(2)))?;
        ch.configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .background_style(WHITE.mix(0.88))
            .border_style(BLACK)
            .draw()?;
    }

    // Panel 2: Loss & Erosion Channels (Reflect + Deviate + Sputter %)
    {
        let mut ch = ChartBuilder::on(&areas[1])
            .caption("Loss & Erosion Channels (%)", ("sans-serif", 20))
            .margin(12)
            .x_label_area_size(34)
            .y_label_area_size(56)
            .build_cartesian_2d(0.0..t_max, 0.0_f64..105.0_f64)?;
        ch.configure_mesh()
            .x_desc("Time (fs)")
            .y_desc("Ion Share (%)")
            .light_line_style(TRANSPARENT)
            .draw()?;
        ch.draw_series(LineSeries::new(rows.iter().map(|r| (r.t, r.refl)), c_red.mix(0.22).stroke_width(2)))?;
        ch.draw_series(LineSeries::new(rows.iter().map(|r| (r.t, r.dev)), c_amber.mix(0.22).stroke_width(2)))?;
        ch.draw_series(LineSeries::new(rows.iter().map(|r| (r.t, r.sput)), c_purple.mix(0.22).stroke_width(2)))?;
        ch.draw_series(LineSeries::new(
            rows.iter().filter(|r| r.t <= t_cur).map(|r| (r.t, r.refl)),
            c_red.stroke_width(3),
        ))?
        .label("Reflect (%)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 18, y)], c_red.stroke_width(3)));
        ch.draw_series(LineSeries::new(
            rows.iter().filter(|r| r.t <= t_cur).map(|r| (r.t, r.dev)),
            c_amber.stroke_width(3),
        ))?
        .label("Deviate (%)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 18, y)], c_amber.stroke_width(3)));
        ch.draw_series(LineSeries::new(
            rows.iter().filter(|r| r.t <= t_cur).map(|r| (r.t, r.sput)),
            c_purple.stroke_width(3),
        ))?
        .label("Sputter (%)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 18, y)], c_purple.stroke_width(3)));
        ch.draw_series(LineSeries::new(vec![(t_cur, 0.0), (t_cur, 105.0)], BLACK.stroke_width(2)))?;
        ch.configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .background_style(WHITE.mix(0.88))
            .border_style(BLACK)
            .draw()?;
    }

    // Panel 3: Mean Penetration Depth z(t)
    {
        let d_min = rows.iter().map(|r| r.depth).fold(f64::INFINITY, f64::min).min(-6.0);
        let d_max = rows.iter().map(|r| r.depth).fold(f64::NEG_INFINITY, f64::max).max(10.0) + 2.0;
        let mut ch = ChartBuilder::on(&areas[2])
            .caption("Mean Ion Penetration Depth z(t)", ("sans-serif", 20))
            .margin(12)
            .x_label_area_size(34)
            .y_label_area_size(56)
            .build_cartesian_2d(0.0..t_max, d_min..d_max)?;
        ch.configure_mesh()
            .x_desc("Time (fs)")
            .y_desc("Depth (A)")
            .light_line_style(TRANSPARENT)
            .draw()?;
        ch.draw_series(LineSeries::new(rows.iter().map(|r| (r.t, r.depth)), c_blue.mix(0.22).stroke_width(2)))?;
        ch.draw_series(LineSeries::new(
            rows.iter().filter(|r| r.t <= t_cur).map(|r| (r.t, r.depth)),
            c_blue.stroke_width(3),
        ))?;
        ch.draw_series(LineSeries::new(vec![(t_cur, d_min), (t_cur, d_max)], BLACK.stroke_width(2)))?;
    }

    // Panel 4: 1440-Atom Crystal Temperature & Thermostat Limits
    {
        let t_hi = rows.iter().map(|r| r.temp).fold(520.0_f64, f64::max) + 20.0;
        let mut ch = ChartBuilder::on(&areas[3])
            .caption("Crystal Temperature & Thermostat (300 K / 500 K)", ("sans-serif", 20))
            .margin(12)
            .x_label_area_size(34)
            .y_label_area_size(56)
            .build_cartesian_2d(0.0..t_max, 250.0..t_hi)?;
        ch.configure_mesh()
            .x_desc("Time (fs)")
            .y_desc("Temp (K)")
            .light_line_style(TRANSPARENT)
            .draw()?;
        ch.draw_series(LineSeries::new(vec![(0.0, 300.0), (t_max, 300.0)], c_teal.mix(0.55).stroke_width(2)))?;
        ch.draw_series(LineSeries::new(vec![(0.0, 500.0), (t_max, 500.0)], c_purple.mix(0.55).stroke_width(2)))?;
        ch.draw_series(LineSeries::new(rows.iter().map(|r| (r.t, r.temp)), c_red.mix(0.22).stroke_width(2)))?;
        ch.draw_series(LineSeries::new(
            rows.iter().filter(|r| r.t <= t_cur).map(|r| (r.t, r.temp)),
            c_red.stroke_width(3),
        ))?;
        ch.draw_series(LineSeries::new(vec![(t_cur, 250.0), (t_cur, t_hi)], BLACK.stroke_width(2)))?;
    }

    root.present()?;
    Ok(())
}

/// Renders a 1280x720 animated 4-panel dashboard (`ensemble_anim.mp4` + `ensemble_anim.gif`)
/// directly from `ensemble_10k_timeseries.csv`.
pub fn render_ensemble_video(dir: &str) -> Res {
    let csv_path = format!("{dir}/ensemble_10k_timeseries.csv");
    if !Path::new(&csv_path).exists() {
        return Ok(());
    }
    crate::plot::ensure_font()?;
    let rows = load_ensemble_csv(&csv_path)?;
    if rows.len() < 4 {
        return Ok(());
    }
    let t_max = rows.last().map(|r| r.t).unwrap_or(300.0).max(1.0);

    // 1. Lightweight animated GIF (800x450, 50 uniform frames)
    {
        let (gw, gh) = (800u32, 450u32);
        let gif_path = format!("{dir}/ensemble_anim.gif");
        let mut file = BufWriter::new(File::create(&gif_path)?);
        let mut enc = gif::Encoder::new(&mut file, gw as u16, gh as u16, &[])?;
        enc.set_repeat(gif::Repeat::Infinite)?;
        let n_gif = 50usize;
        let gif_frames: Vec<Vec<u8>> = (0..=n_gif)
            .into_par_iter()
            .map(|k| {
                let t_cur = t_max * (k as f64 / n_gif as f64);
                let mut buf = vec![0u8; (gw * gh * 3) as usize];
                let _ = render_ensemble_frame(&mut buf, gw, gh, &rows, t_cur);
                buf
            })
            .collect();
        for buf in &gif_frames {
            let mut fr = gif::Frame::from_rgb_speed(gw as u16, gh as u16, buf, 12);
            fr.delay = 8;
            enc.write_frame(&fr)?;
        }
        println!("  Ensemble Anim GIF:  {gif_path}");
    }

    // 2. Smooth 1280x720 24fps MP4 via ffmpeg (120 uniform frames = 5.0 s)
    let mp4_path = format!("{dir}/ensemble_anim.mp4");
    let child = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args(["-s", "1280x720", "-r", "24", "-i", "-"])
        .args([
            "-vf",
            "format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            &mp4_path,
        ])
        .stdin(std::process::Stdio::piped())
        .spawn();
    match child {
        Ok(mut c) => {
            let mut pipe = c.stdin.take().ok_or("no stdin pipe to ffmpeg")?;
            let n_mp4 = 120usize;
            const CHUNK: usize = 16;
            for c_start in (0..=n_mp4).step_by(CHUNK) {
                let c_end = (c_start + CHUNK).min(n_mp4 + 1);
                let rendered: Vec<Vec<u8>> = (c_start..c_end)
                    .into_par_iter()
                    .map(|k| {
                        let t_cur = t_max * (k as f64 / n_mp4 as f64);
                        let mut buf = vec![0u8; 1280 * 720 * 3];
                        let _ = render_ensemble_frame(&mut buf, 1280, 720, &rows, t_cur);
                        buf
                    })
                    .collect();
                for buf in &rendered {
                    pipe.write_all(buf)?;
                }
            }
            drop(pipe);
            if !c.wait()?.success() {
                return Err("ffmpeg failed on ensemble_anim.mp4".into());
            }
            println!("  Ensemble Anim MP4:  {mp4_path} (1280x720 4-Panel Dashboard)");
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            println!("  ffmpeg not found:   ensemble_anim.mp4 skipped");
        }
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

pub fn render_all(dir: &str) -> Res {
    let m = load_movie_bin(&format!("{dir}/movie.bin"))?;
    write_xyz(&m, &format!("{dir}/single_ion_trajectory.xyz"))?;
    println!("  OVITO/VMD XYZ:      {dir}/single_ion_trajectory.xyz");
    write_viewer_html(&m, &format!("{dir}/viewer.html"))?;
    println!("  3D WebGL2 studio:   {dir}/viewer.html");
    write_gif(&m, &format!("{dir}/movie.gif"))?;
    println!("  Animated GIF:       {dir}/movie.gif");
    if write_mp4(&m, &format!("{dir}/movie.mp4"))? {
        println!(
            "  HD 3D MP4 video:    {dir}/movie.mp4 (1280x720 TrueType Legend + 3D Spheres @ 30fps)"
        );
    } else {
        println!("  ffmpeg not found:   movie.mp4 skipped (viewer.html + movie.gif ready)");
    }
    Ok(())
}

/// Exports 5 HD 1280x720 3D PNG keyframes spanning approach, impact, peak cascade, and final state.
pub fn export_stills(dir: &str) -> Res {
    let m = load_movie_bin(&format!("{dir}/movie.bin"))?;
    if m.frames.is_empty() {
        return Ok(());
    }
    let n = active_frame_count(&m);
    let peak_recoil_idx = m
        .frames
        .iter()
        .enumerate()
        .max_by_key(|(_, f)| f.recoil_count)
        .map(|(i, _)| i)
        .unwrap_or(n / 3);
    let key_indices = [
        0usize,
        (n / 4).clamp(1, n - 1),
        (n / 2).clamp(1, n - 1),
        ((3 * n) / 4).clamp(1, n - 1),
        peak_recoil_idx.min(n - 1).max(n.saturating_sub(18)),
    ];
    let ctx = AtomStudio3D::new(&m)?;
    let rendered_stills: Vec<(usize, Vec<u8>)> = key_indices
        .into_par_iter()
        .enumerate()
        .map(|(k, idx)| {
            let mut rgb = vec![0u8; HD_W * HD_H * 3];
            ctx.render_frame(&m, idx, &mut rgb);
            (k, rgb)
        })
        .collect();
    for (k, rgb) in rendered_stills {
        let path = format!("{dir}/still_{k}.png");
        image::save_buffer(&path, &rgb, HD_W as u32, HD_H as u32, image::ColorType::Rgb8)?;
    }
    println!(
        "  Exported {} HD 3D PNG stills (1280x720) to {dir}/still_*.png",
        key_indices.len()
    );
    Ok(())
}
