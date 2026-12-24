//! Ground-state electron configuration of neutral atoms.

use bspc_types::AtomicNumber;

/// Relativistic electronic subshell occupation $(n, \kappa, \text{electrons})$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubshellOccupation {
    /// Principal quantum number $n \ge 1$.
    pub n: u8,
    /// Relativistic quantum number $\kappa \ne 0$.
    pub kappa: i32,
    /// Number of electrons occupying this subshell ($1 \le q \le 2|\kappa|$).
    pub electrons: u8,
}

/// Standard relativistic Aufbau filling sequence `(n, kappa)` covering $Z = 1..=118$.
const AUFBAU_SUBSHELLS: [(u8, i32); 32] = [
    (1, -1), // 1s1/2 (2)
    (2, -1), // 2s1/2 (2)
    (2, 1),  // 2p1/2 (2)
    (2, -2), // 2p3/2 (4)
    (3, -1), // 3s1/2 (2)
    (3, 1),  // 3p1/2 (2)
    (3, -2), // 3p3/2 (4)
    (4, -1), // 4s1/2 (2)
    (3, 2),  // 3d3/2 (4)
    (3, -3), // 3d5/2 (6)
    (4, 1),  // 4p1/2 (2)
    (4, -2), // 4p3/2 (4)
    (5, -1), // 5s1/2 (2)
    (4, 2),  // 4d3/2 (4)
    (4, -3), // 4d5/2 (6)
    (5, 1),  // 5p1/2 (2)
    (5, -2), // 5p3/2 (4)
    (6, -1), // 6s1/2 (2)
    (4, 3),  // 4f5/2 (6)
    (4, -4), // 4f7/2 (8)
    (5, 2),  // 5d3/2 (4)
    (5, -3), // 5d5/2 (6)
    (6, 1),  // 6p1/2 (2)
    (6, -2), // 6p3/2 (4)
    (7, -1), // 7s1/2 (2)
    (5, 3),  // 5f5/2 (6)
    (5, -4), // 5f7/2 (8)
    (6, 2),  // 6d3/2 (4)
    (6, -3), // 6d5/2 (6)
    (7, 1),  // 7p1/2 (2)
    (7, -2), // 7p3/2 (4)
    (8, -1), // 8s1/2 (2)
];

/// Generate the ground-state relativistic electronic configuration for a neutral atom of charge `z`.
pub fn electronic_configuration(z: AtomicNumber) -> Vec<SubshellOccupation> {
    let mut remaining = z.value();
    let mut out = Vec::new();
    for &(n, kappa) in &AUFBAU_SUBSHELLS {
        if remaining == 0 {
            break;
        }
        let capacity = (2 * kappa.abs()) as u8;
        let fill = remaining.min(capacity);
        out.push(SubshellOccupation {
            n,
            kappa,
            electrons: fill,
        });
        remaining -= fill;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn electronic_configuration_sums_to_z_for_all_elements() {
        for z_val in 1..=118u8 {
            let z = AtomicNumber::new(z_val).expect("valid");
            let cfg = electronic_configuration(z);
            let total: u16 = cfg.iter().map(|s| u16::from(s.electrons)).sum();
            assert_eq!(total, u16::from(z_val));
        }
    }
}
