use rand::Rng;
use bytemuck::{Pod, Zeroable};
/// Base station in a cellular topology.
#[derive(Clone, Debug, Pod, Zeroable, Copy)]
#[repr(C)]
pub struct BS {
    pub position: [f32; 3],
    pub cell_id: u32,
    pub bandwidth_mhz: f32,
    pub tx_power_dbm: f32,
    pub height: f32,
}

/// User equipment in a cellular topology.
#[derive(Clone, Debug, Default)]
pub struct UE {
    pub position: [f32; 3],
    pub ue_id: u32,
    pub serving_bs: Option<u32>,
    pub sinr_db: f32,
    pub throughput_mbps: f32,
}

/// Hexagonal cell.
#[derive(Clone, Debug)]
pub struct Hexagon {
    pub center: [f32; 3],
    pub radius: f32,
    pub bs: BS,
}

/// Hexagonal spiral grid of cells.
#[derive(Clone, Debug)]
pub struct HexGrid {
    pub num_rings: usize,
    pub isd_m: f32, // Inter-site distance
}

impl HexGrid {
    /// Create a hexagonal grid.
    pub fn new(num_rings: usize, isd_m: f32) -> Self {
        Self { num_rings, isd_m }
    }

    /// Total number of cells in the grid.
    pub fn total_cells(&self) -> usize {
        1 + 3 * self.num_rings * (self.num_rings + 1)
    }

    /// Generate topology with UEs dropped uniformly in cells.
    pub fn generate(&self, num_ue_per_cell: u32, rng: &mut impl Rng) -> (Vec<BS>, Vec<UE>) {
        let n_cells = self.total_cells();
        let mut bses = Vec::with_capacity(n_cells);
        let mut ues = Vec::new();

        for i in 0..n_cells {
            let angle = (i as f32) * std::f32::consts::TAU / (n_cells as f32);
            let dist = (i as f32).sqrt() * self.isd_m;
            let bs = BS {
                position: [dist * angle.cos(), dist * angle.sin(), 25.0],
                cell_id: i as u32,
                bandwidth_mhz: 100.0,
                tx_power_dbm: 46.0,
                height: 25.0,
            };
            bses.push(bs);

            for _ in 0..num_ue_per_cell {
                let ue_x = rng.random_range(0.0..self.isd_m * 2.0) - self.isd_m;
                let ue_y = rng.random_range(0.0..self.isd_m * 2.0) - self.isd_m;
                let ue = UE {
                    position: [ue_x, ue_y, 1.5],
                    ue_id: ues.len() as u32,
                    serving_bs: None,
                    sinr_db: -20.0,
                    throughput_mbps: 0.0,
                };
                ues.push(ue);
            }
        }

        // Assign serving BS to each UE
        for ue in ues.iter_mut() {
            let mut best_dist = f32::MAX;
            let mut best_bs = None;
            for (i, bs) in bses.iter().enumerate() {
                let d = ((ue.position[0] - bs.position[0]).powi(2)
                    + (ue.position[1] - bs.position[1]).powi(2)
                    + (ue.position[2] - bs.position[2]).powi(2))
                .sqrt();
                if d < best_dist {
                    best_dist = d;
                    best_bs = Some(i as u32);
                }
            }
            ue.serving_bs = best_bs;
        }

        (bses, ues)
    }
}

/// Distance in 3D.
pub fn distance_3d(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Distance in 2D (ignore height).
pub fn distance_2d(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// 3GPP TR38.901 UMa LOS path loss: 28 + 22*log10(d_3d) + 20*log10(fc_GHz)
pub fn path_loss_um_los(tx_pos: [f32; 3], rx_pos: [f32; 3], freq_ghz: f32) -> f32 {
    let d = distance_3d(tx_pos, rx_pos);
    if d < 10.0 { return 28.0 + 20.0 * freq_ghz.log10(); }
    28.0 + 22.0 * d.log10() + 20.0 * freq_ghz.log10()
}

/// 3GPP TR38.901 UMa NLOS path loss: 36.9*log10(d_2d) + 26*log10(fc_GHz) + 22
pub fn path_loss_um_nlos(tx_pos: [f32; 3], rx_pos: [f32; 3], freq_ghz: f32) -> f32 {
    let d = distance_2d(tx_pos, rx_pos);
    if d < 1.0 { return 36.9 + 26.0 * freq_ghz.log10() + 22.0; }
    36.9 * d.log10() + 26.0 * freq_ghz.log10() + 22.0
}

/// 3GPP TR38.901 UMi LOS path loss: 22.7*log10(d_3d) + 26*log10(fc_GHz) + 20.4
pub fn path_loss_umi_los(tx_pos: [f32; 3], rx_pos: [f32; 3], freq_ghz: f32) -> f32 {
    let d = distance_3d(tx_pos, rx_pos);
    if d < 10.0 { return 22.7 * 10.0_f32.log10() + 26.0 * freq_ghz.log10() + 20.4; }
    22.7 * d.log10() + 26.0 * freq_ghz.log10() + 20.4
}

/// 3GPP TR38.901 UMi NLOS path loss: 20*log10(d_2d) + 28 + 40*log10(h_BS) + 26*log10(fc_GHz)
pub fn path_loss_umi_nlos(tx_pos: [f32; 3], rx_pos: [f32; 3], freq_ghz: f32, bs_height: f32) -> f32 {
    let d = distance_2d(tx_pos, rx_pos);
    if d < 1.0 { return 28.0 + 40.0 * bs_height.log10() + 26.0 * freq_ghz.log10(); }
    20.0 * d.log10() + 28.0 + 40.0 * bs_height.log10() + 26.0 * freq_ghz.log10()
}

/// Check if LOS is likely based on height difference.
pub fn is_los(tx_pos: [f32; 3], rx_pos: [f32; 3], bs_height: f32) -> bool {
    let d = distance_2d(tx_pos, rx_pos);
    if d == 0.0 { return true; }
    let angle = ((bs_height - rx_pos[2]) / d).atan();
    angle > 0.1 // roughly > 5 degrees elevation
}

/// Find serving BS (best signal strength).
pub fn find_serving_bs(ue_pos: [f32; 3], bses: &[BS]) -> (usize, f32) {
    let mut best_idx = 0;
    let mut best_pl = f32::MAX;
    for (i, bs) in bses.iter().enumerate() {
        let pl = path_loss_um_los(bs.position, ue_pos, 3.5);
        if pl < best_pl {
            best_pl = pl;
            best_idx = i;
        }
    }
    (best_idx, best_pl)
}

/// Generate hexgrid topology.
pub fn gen_hexgrid_topology(
    num_rings: usize,
    isd_m: f32,
    num_ue_per_cell: u32,
) -> (Vec<BS>, Vec<UE>) {
    let grid = HexGrid::new(num_rings, isd_m);
    let mut rng = rand::rng();
    grid.generate(num_ue_per_cell, &mut rng)
}

/// Generate 3GPP TR38.901 multicell topology (simplified).
pub fn gen_tr38901_multicell_topology(
    num_cells: usize,
    isd_m: f32,
    num_ue_per_cell: u32,
    freq_ghz: f32,
) -> (Vec<BS>, Vec<UE>) {
    let mut bses = Vec::with_capacity(num_cells);
    let mut ues = Vec::new();
    let mut rng = rand::rng();

    for i in 0..num_cells {
        let angle = (i as f32) * std::f32::consts::TAU / (num_cells as f32);
        let dist = (num_cells as f32).sqrt() * isd_m;
        let bs = BS {
            position: [dist * angle.cos(), dist * angle.sin(), 25.0],
            cell_id: i as u32,
            bandwidth_mhz: 100.0,
            tx_power_dbm: 46.0,
            height: 25.0,
        };
        bses.push(bs);

        for _ in 0..num_ue_per_cell {
            let ue = UE {
                position: [
                    rng.random_range(-50.0..50.0),
                    rng.random_range(-50.0..50.0),
                    1.5,
                ],
                ue_id: ues.len() as u32,
                serving_bs: None,
                sinr_db: -20.0,
                throughput_mbps: 0.0,
            };
            ues.push(ue);
        }
    }

    // Assign serving BS
    for ue in ues.iter_mut() {
        let (idx, _) = find_serving_bs(ue.position, &bses);
        ue.serving_bs = Some(idx as u32);
    }

    (bses, ues)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hexgrid_total_cells() {
        assert_eq!(HexGrid::new(0, 500.0).total_cells(), 1);
        assert_eq!(HexGrid::new(1, 500.0).total_cells(), 7);
        assert_eq!(HexGrid::new(2, 500.0).total_cells(), 19);
    }

    #[test]
    fn test_distance_3d() {
        let a = [0.0, 0.0, 0.0];
        let b = [3.0, 4.0, 0.0];
        assert!((distance_3d(a, b) - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_path_loss_increases_with_distance() {
        let tx = [0.0, 0.0, 25.0];
        let rx1 = [50.0, 0.0, 1.5];
        let rx2 = [500.0, 0.0, 1.5];
        assert!(path_loss_um_los(tx, rx1, 3.5) < path_loss_um_los(tx, rx2, 3.5));
    }
}
