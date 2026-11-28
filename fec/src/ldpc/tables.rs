//! Real 3GPP TS 38.212 BG1/BG2 basegraph tables, lifted via cyclic shifts.
//!
//! Tables are taken verbatim from the Sionna Python reference (Apache-2.0);
//! parsing replicates `_load_basegraph` from Sionna's LDPC encoder.

pub const BG1_ROWS: usize = 46;
pub const BG1_COLS: usize = 68;
pub const BG2_ROWS: usize = 42;
pub const BG2_COLS: usize = 52;

static BG1_CSV: &str = include_str!("data/5G_bg1.csv");
static BG2_CSV: &str = include_str!("data/5G_bg2.csv");

#[derive(Clone, Debug)]
pub struct BGCell {
    pub row: usize,
    pub col: usize,
    pub shifts: [i32; 8],
}

fn parse_csv(csv: &str) -> Vec<BGCell> {
    let mut cells = Vec::new();
    let mut r_ind = 0usize;
    for (li, line) in csv.lines().enumerate() {
        if li < 2 {
            continue;
        }
        let fields: Vec<&str> = line.split(';').collect();
        if fields.len() < 2 {
            continue;
        }
        if !fields[0].trim().is_empty() {
            r_ind = fields[0].trim().parse().expect("row index parse");
        }
        let col_str = fields[1].trim();
        if col_str.is_empty() {
            continue;
        }
        let col: usize = col_str.parse().expect("col index parse");
        let mut shifts = [-1i32; 8];
        for (i_ls, slot) in shifts.iter_mut().enumerate() {
            let idx = i_ls + 2;
            if idx < fields.len() {
                let v = fields[idx].trim();
                if !v.is_empty() {
                    *slot = v.parse().expect("shift parse");
                }
            }
        }
        cells.push(BGCell { row: r_ind, col, shifts });
    }
    cells
}

static BG1_CELLS: std::sync::OnceLock<Vec<BGCell>> = std::sync::OnceLock::new();
static BG2_CELLS: std::sync::OnceLock<Vec<BGCell>> = std::sync::OnceLock::new();

pub fn bg1_cells() -> &'static Vec<BGCell> {
    BG1_CELLS.get_or_init(|| parse_csv(BG1_CSV))
}

pub fn bg2_cells() -> &'static Vec<BGCell> {
    BG2_CELLS.get_or_init(|| parse_csv(BG2_CSV))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseGraphForTables {
    BG1,
    BG2,
}

pub fn load_bm(bg: BaseGraphForTables, i_ls: usize) -> Vec<Vec<i32>> {
    let (cells, rows, cols) = match bg {
        BaseGraphForTables::BG1 => (bg1_cells(), BG1_ROWS, BG1_COLS),
        BaseGraphForTables::BG2 => (bg2_cells(), BG2_ROWS, BG2_COLS),
    };
    let mut bm = vec![vec![-1i32; cols]; rows];
    for cell in cells {
        if i_ls < 8 && cell.shifts[i_ls] >= 0 {
            bm[cell.row][cell.col] = cell.shifts[i_ls];
        }
    }
    bm
}

pub fn lift_bm(bm: &[Vec<i32>], z: usize) -> Vec<Vec<usize>> {
    let rows = bm.len() * z;
    let mut h = vec![Vec::new(); rows];
    let mut seen = vec![std::collections::BTreeSet::new(); rows];
    for (r, row) in bm.iter().enumerate() {
        for (c, &shift) in row.iter().enumerate() {
            if shift < 0 {
                continue;
            }
            let shift = shift as usize % z;
            for i in 0..z {
                let row_idx = r * z + i;
                let col_idx = c * z + (i + shift) % z;
                if seen[row_idx].insert(col_idx) {
                    h[row_idx].push(col_idx);
                }
            }
        }
    }
    h
}

const SEL_LIFTING_TABLE: [[usize; 8]; 8] = [
    [2, 4, 8, 16, 32, 64, 128, 256],
    [3, 6, 12, 24, 48, 96, 192, 384],
    [5, 10, 20, 40, 80, 160, 320, 0],
    [7, 14, 28, 56, 112, 224, 0, 0],
    [9, 18, 36, 72, 144, 288, 0, 0],
    [11, 22, 44, 88, 176, 352, 0, 0],
    [13, 26, 52, 104, 208, 0, 0, 0],
    [15, 30, 60, 120, 240, 0, 0, 0],
];

pub fn select_lifting(k: usize, bg: BaseGraphForTables) -> (usize, usize, usize, usize) {
    let k_b_sel = match bg {
        BaseGraphForTables::BG1 => 22,
        BaseGraphForTables::BG2 => {
            if k > 640 {
                10
            } else if k > 560 {
                9
            } else if k > 192 {
                8
            } else {
                6
            }
        }
    };

    let mut min_val = usize::MAX;
    let mut z = 0usize;
    let mut i_ls = 0usize;
    for (i, s) in SEL_LIFTING_TABLE.iter().enumerate() {
        for &s1 in s {
            if s1 == 0 {
                continue;
            }
            let x = k_b_sel * s1;
            if x >= k && x < min_val {
                min_val = x;
                z = s1;
                i_ls = i;
            }
        }
    }

    let k_b = match bg {
        BaseGraphForTables::BG1 => 22,
        BaseGraphForTables::BG2 => 10,
    };
    let k_ldpc = k_b * z;
    (z, i_ls, k_b, k_ldpc)
}

pub fn select_basegraph(k: usize, r: f64, bg: Option<BaseGraphForTables>) -> BaseGraphForTables {
    match bg {
        Some(b) => b,
        None => {
            if k <= 292 {
                BaseGraphForTables::BG2
            } else if k <= 3824 && r <= 0.67 {
                BaseGraphForTables::BG2
            } else if r <= 0.25 {
                BaseGraphForTables::BG2
            } else {
                BaseGraphForTables::BG1
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_csv_parse_bg1_dimensions() {
        let cells = bg1_cells();
        assert!(!cells.is_empty());
        let max_row = cells.iter().map(|c| c.row).max().unwrap();
        let max_col = cells.iter().map(|c| c.col).max().unwrap();
        assert!(max_row < BG1_ROWS);
        assert!(max_col < BG1_COLS);
    }

    #[test]
    fn test_csv_parse_bg1_shifts() {
        let cells = bg1_cells();
        let cell = cells.iter().find(|c| c.row == 0 && c.col == 0).unwrap();
        assert_eq!(cell.shifts[0], 250);
    }

    #[test]
    fn test_bm_lift_bg1_z2() {
        let bm = load_bm(BaseGraphForTables::BG1, 0);
        assert_eq!(bm.len(), BG1_ROWS);
        assert_eq!(bm[0].len(), BG1_COLS);
        let h = lift_bm(&bm, 2);
        assert_eq!(h.len(), BG1_ROWS * 2);
        for row in h.iter() {
            assert!(!row.is_empty());
            assert!(row.len() < 100);
        }
    }

    #[test]
    fn test_select_lifting_bg1() {
        let (z, _i_ls, k_b, k_ldpc) = select_lifting(100, BaseGraphForTables::BG1);
        assert!(k_b * z >= 100);
        assert_eq!(k_ldpc, 22 * z);
    }

    #[test]
    fn test_select_lifting_bg2() {
        let (z, _i_ls, k_b, k_ldpc) = select_lifting(100, BaseGraphForTables::BG2);
        assert_eq!(k_b, 10);
        assert!(k_b * z >= 100);
        assert_eq!(k_ldpc, 10 * z);
    }
}
