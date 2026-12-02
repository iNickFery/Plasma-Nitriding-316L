//! Exact FCC AISI 316L Stainless Steel crystal builder (default 6x6x10 = 1440 atoms,
//! 70% Fe, 18% Cr, 12% Ni, 20 atomic layers along [001]) with Maxwell-Boltzmann thermalization.

use crate::physics::{KB_EV_PER_K, MV2_TO_EV, Rng64, Species, Vec3, kinetic_energy_ev};

/// Experimental FCC AISI 316L lattice parameter (Angstrom).
pub const FCC_LATTICE_A0: f64 = 3.59;

#[derive(Clone, Debug)]
pub struct Atom {
    pub species: Species,
    pub pos: Vec3,
    pub init_pos: Vec3,
    pub vel: Vec3,
    pub force: Vec3,
    pub fixed: bool,
    pub thermostat_zone: bool,
    pub sputtered: bool,
    pub active: bool,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct SimulationBox {
    pub cells_x: usize,
    pub cells_y: usize,
    pub cells_z: usize,
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    /// Exact mean Z-coordinate of the top atomic plane (layer 20; ~34.105 A for 10 cells).
    pub z_surface: f64,
    pub atoms: Vec<Atom>,
    pub substrate_count: usize,
    pub count_fe: usize,
    pub count_cr: usize,
    pub count_ni: usize,
}

/// Builds an FCC AISI 316L stainless steel block (`4 * cells_x * cells_y * cells_z` atoms;
/// default `6x6x10` => **1440 atoms**: 1008 Fe, 259 Cr, 173 Ni) thermalized at `temp_k` K.
pub fn build_steel_316l(
    cells_x: usize,
    cells_y: usize,
    cells_z: usize,
    seed: u64,
    temp_k: f64,
) -> SimulationBox {
    let mut rng = Rng64::new(seed);
    let total = cells_x * cells_y * cells_z * 4;
    let lx = cells_x as f64 * FCC_LATTICE_A0;
    let ly = cells_y as f64 * FCC_LATTICE_A0;
    let lz = cells_z as f64 * FCC_LATTICE_A0;

    let n_fe = ((total as f64) * 0.70).round() as usize;
    let n_cr = ((total as f64) * 0.18).round() as usize;
    let n_ni = total.saturating_sub(n_fe + n_cr);

    let mut species_pool = Vec::with_capacity(total);
    species_pool.extend(std::iter::repeat_n(Species::Fe, n_fe));
    species_pool.extend(std::iter::repeat_n(Species::Cr, n_cr));
    species_pool.extend(std::iter::repeat_n(Species::Ni, n_ni));
    rng.shuffle(&mut species_pool);

    let basis = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.5, 0.5, 0.0),
        Vec3::new(0.5, 0.0, 0.5),
        Vec3::new(0.0, 0.5, 0.5),
    ];

    let mut atoms = Vec::with_capacity(total + 64);
    let mut idx = 0usize;
    let therm_z_max = (0.42 * lz).max(2.2 * FCC_LATTICE_A0);

    for iz in 0..cells_z {
        for iy in 0..cells_y {
            for ix in 0..cells_x {
                for b in &basis {
                    let x = (ix as f64 + b.x) * FCC_LATTICE_A0;
                    let y = (iy as f64 + b.y) * FCC_LATTICE_A0;
                    let z = (iz as f64 + b.z) * FCC_LATTICE_A0;
                    let species = species_pool[idx];
                    let fixed = z < 0.75 * FCC_LATTICE_A0;
                    let thermostat_zone = !fixed && z < therm_z_max;

                    atoms.push(Atom {
                        species,
                        pos: Vec3::new(x, y, z),
                        init_pos: Vec3::new(x, y, z),
                        vel: Vec3::zero(),
                        force: Vec3::zero(),
                        fixed,
                        thermostat_zone,
                        sputtered: false,
                        active: true,
                    });
                    idx += 1;
                }
            }
        }
    }

    let mut total_momentum = Vec3::zero();
    let mut total_mobile_mass = 0.0;
    let mut mobile_count = 0usize;

    for atom in &mut atoms {
        if atom.fixed {
            continue;
        }
        let m = atom.species.mass_amu();
        let sigma = ((KB_EV_PER_K * temp_k) / (m * MV2_TO_EV)).sqrt();
        let v = Vec3::new(
            rng.normal(0.0, sigma),
            rng.normal(0.0, sigma),
            rng.normal(0.0, sigma),
        );
        atom.vel = v;
        total_momentum += v * m;
        total_mobile_mass += m;
        mobile_count += 1;
    }

    let v_cm = total_momentum * (1.0 / total_mobile_mass.max(1e-12));
    let mut ke_sum = 0.0;
    for atom in &mut atoms {
        if atom.fixed {
            continue;
        }
        atom.vel -= v_cm;
        ke_sum += kinetic_energy_ev(atom.species.mass_amu(), atom.vel.norm_sq());
    }
    let current_temp = (2.0 * ke_sum) / (3.0 * mobile_count.max(1) as f64 * KB_EV_PER_K);
    if current_temp > 1e-9 {
        let scale = (temp_k / current_temp).sqrt();
        for atom in &mut atoms {
            if !atom.fixed {
                atom.vel = atom.vel * scale;
            }
        }
    }

    let mut sim = SimulationBox {
        cells_x,
        cells_y,
        cells_z,
        lx,
        ly,
        lz,
        z_surface: lz - 0.5 * FCC_LATTICE_A0,
        atoms,
        substrate_count: total,
        count_fe: n_fe,
        count_cr: n_cr,
        count_ni: n_ni,
    };
    sim.refresh_z_surface();
    sim
}

impl SimulationBox {
    /// Recomputes `z_surface` as the exact mean Z of the top un-sputtered atomic plane
    /// (all substrate atoms within 0.40 * a0 of the highest equilibrium layer).
    pub fn refresh_z_surface(&mut self) {
        let mut max_z = f64::NEG_INFINITY;
        for a in &self.atoms[..self.substrate_count] {
            if a.active && !a.sputtered && a.pos.z > max_z {
                max_z = a.pos.z;
            }
        }
        if !max_z.is_finite() {
            self.z_surface = self.lz - 0.5 * FCC_LATTICE_A0;
            return;
        }
        let cutoff = max_z - 0.40 * FCC_LATTICE_A0;
        let mut sum_z = 0.0;
        let mut cnt = 0usize;
        for a in &self.atoms[..self.substrate_count] {
            if a.active && !a.sputtered && a.pos.z >= cutoff {
                sum_z += a.pos.z;
                cnt += 1;
            }
        }
        if cnt > 0 {
            self.z_surface = sum_z / cnt as f64;
        }
    }
}
