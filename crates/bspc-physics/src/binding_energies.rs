//! Atomic electron binding energies: experimental subshell values ($K, L_1, L_2, L_3, M_1$) for
//! $Z = 1\text{–}92$, and the total of all electrons.
//!
//! Subshell data transcribed verbatim from Table 1-1 of the LBNL X-Ray Data Booklet
//! (A. C. Thompson et al., LBNL/PUB-490; G. P. Williams 2001, based on Bearden & Burr 1967,
//! Cardona & Ley 1978, and Fuggle & Mårtensson 1980), in electron volts (eV).

use bspc_types::AtomicNumber;

/// Columns: `[K (1s), L1 (2s), L2 (2p1/2), L3 (2p3/2), M1 (3s)]` in eV for `Z = 1..=92`.
/// A value of `0.0` indicates an unoccupied or unmeasured subshell.
const BINDING_EV: [[f64; 5]; 92] = [
    [13.6, 0.0, 0.0, 0.0, 0.0],                     // 1 H
    [24.6, 0.0, 0.0, 0.0, 0.0],                     // 2 He
    [54.7, 0.0, 0.0, 0.0, 0.0],                     // 3 Li
    [111.5, 0.0, 0.0, 0.0, 0.0],                    // 4 Be
    [188.0, 0.0, 0.0, 0.0, 0.0],                    // 5 B
    [284.2, 0.0, 0.0, 0.0, 0.0],                    // 6 C
    [409.9, 37.3, 0.0, 0.0, 0.0],                   // 7 N
    [543.1, 41.6, 0.0, 0.0, 0.0],                   // 8 O
    [696.7, 0.0, 0.0, 0.0, 0.0],                    // 9 F
    [870.2, 48.5, 21.7, 21.6, 0.0],                 // 10 Ne
    [1070.8, 63.5, 30.65, 30.81, 0.0],              // 11 Na
    [1303.0, 88.7, 49.78, 49.50, 0.0],              // 12 Mg
    [1559.6, 117.8, 72.95, 72.55, 0.0],             // 13 Al
    [1839.0, 149.7, 99.82, 99.42, 0.0],             // 14 Si
    [2145.5, 189.0, 136.0, 135.0, 0.0],             // 15 P
    [2472.0, 230.9, 163.6, 162.5, 0.0],             // 16 S
    [2822.4, 270.0, 202.0, 200.0, 0.0],             // 17 Cl
    [3205.9, 326.3, 250.6, 248.4, 29.3],            // 18 Ar
    [3608.4, 378.6, 297.3, 294.6, 34.8],            // 19 K
    [4038.5, 438.4, 349.7, 346.2, 44.3],            // 20 Ca
    [4492.0, 498.0, 403.6, 398.7, 51.1],            // 21 Sc
    [4966.0, 560.9, 460.2, 453.8, 58.7],            // 22 Ti
    [5465.0, 626.7, 519.8, 512.1, 66.3],            // 23 V
    [5989.0, 696.0, 583.8, 574.1, 74.1],            // 24 Cr
    [6539.0, 769.1, 649.9, 638.7, 82.3],            // 25 Mn
    [7112.0, 844.6, 719.9, 706.8, 91.3],            // 26 Fe
    [7709.0, 925.1, 793.2, 778.1, 101.0],           // 27 Co
    [8333.0, 1008.6, 870.0, 852.7, 110.8],          // 28 Ni
    [8979.0, 1096.7, 952.3, 932.7, 122.5],          // 29 Cu
    [9659.0, 1196.2, 1044.9, 1021.8, 139.8],        // 30 Zn
    [10367.0, 1299.0, 1143.2, 1116.4, 159.5],       // 31 Ga
    [11103.0, 1414.6, 1248.1, 1217.0, 180.1],       // 32 Ge
    [11867.0, 1527.0, 1359.1, 1323.6, 204.7],       // 33 As
    [12658.0, 1652.0, 1474.3, 1433.9, 229.6],       // 34 Se
    [13474.0, 1782.0, 1596.0, 1550.0, 257.0],       // 35 Br
    [14326.0, 1921.0, 1730.9, 1678.4, 292.8],       // 36 Kr
    [15200.0, 2065.0, 1864.0, 1804.0, 326.7],       // 37 Rb
    [16105.0, 2216.0, 2007.0, 1940.0, 358.7],       // 38 Sr
    [17038.0, 2373.0, 2156.0, 2080.0, 392.0],       // 39 Y
    [17998.0, 2532.0, 2307.0, 2223.0, 430.3],       // 40 Zr
    [18986.0, 2698.0, 2465.0, 2371.0, 466.6],       // 41 Nb
    [20000.0, 2866.0, 2625.0, 2520.0, 506.3],       // 42 Mo
    [21044.0, 3043.0, 2793.0, 2677.0, 544.0],       // 43 Tc
    [22117.0, 3224.0, 2967.0, 2838.0, 586.1],       // 44 Ru
    [23220.0, 3412.0, 3146.0, 3004.0, 628.1],       // 45 Rh
    [24350.0, 3604.0, 3330.0, 3173.0, 671.6],       // 46 Pd
    [25514.0, 3806.0, 3524.0, 3351.0, 719.0],       // 47 Ag
    [26711.0, 4018.0, 3727.0, 3538.0, 772.0],       // 48 Cd
    [27940.0, 4238.0, 3938.0, 3730.0, 827.2],       // 49 In
    [29200.0, 4465.0, 4156.0, 3929.0, 884.7],       // 50 Sn
    [30491.0, 4698.0, 4380.0, 4132.0, 946.0],       // 51 Sb
    [31814.0, 4939.0, 4612.0, 4341.0, 1006.0],      // 52 Te
    [33169.0, 5188.0, 4852.0, 4557.0, 1072.0],      // 53 I
    [34561.0, 5453.0, 5107.0, 4786.0, 1148.7],      // 54 Xe
    [35985.0, 5714.0, 5359.0, 5012.0, 1211.0],      // 55 Cs
    [37441.0, 5989.0, 5624.0, 5247.0, 1293.0],      // 56 Ba
    [38925.0, 6266.0, 5891.0, 5483.0, 1362.0],      // 57 La
    [40443.0, 6549.0, 6164.0, 5723.0, 1436.0],      // 58 Ce
    [41991.0, 6835.0, 6440.0, 5964.0, 1511.0],      // 59 Pr
    [43569.0, 7126.0, 6722.0, 6208.0, 1575.0],      // 60 Nd
    [45184.0, 7428.0, 7013.0, 6459.0, 0.0],         // 61 Pm (M1 unmeasured in Table 1-1)
    [46834.0, 7737.0, 7312.0, 6716.0, 1723.0],      // 62 Sm
    [48519.0, 8052.0, 7617.0, 6977.0, 1800.0],      // 63 Eu
    [50239.0, 8376.0, 7930.0, 7243.0, 1881.0],      // 64 Gd
    [51996.0, 8708.0, 8252.0, 7514.0, 1968.0],      // 65 Tb
    [53789.0, 9046.0, 8581.0, 7790.0, 2047.0],      // 66 Dy
    [55618.0, 9394.0, 8918.0, 8071.0, 2128.0],      // 67 Ho
    [57486.0, 9751.0, 9264.0, 8358.0, 2207.0],      // 68 Er
    [59390.0, 10116.0, 9617.0, 8648.0, 2307.0],     // 69 Tm
    [61332.0, 10486.0, 9978.0, 8944.0, 2398.0],     // 70 Yb
    [63314.0, 10870.0, 10349.0, 9244.0, 2491.0],    // 71 Lu
    [65351.0, 11271.0, 10739.0, 9561.0, 2601.0],    // 72 Hf
    [67416.0, 11682.0, 11136.0, 9881.0, 2708.0],    // 73 Ta
    [69525.0, 12100.0, 11544.0, 10207.0, 2820.0],   // 74 W
    [71676.0, 12527.0, 11959.0, 10535.0, 2932.0],   // 75 Re
    [73871.0, 12968.0, 12385.0, 10871.0, 3049.0],   // 76 Os
    [76111.0, 13419.0, 12824.0, 11215.0, 3174.0],   // 77 Ir
    [78395.0, 13880.0, 13273.0, 11564.0, 3296.0],   // 78 Pt
    [80725.0, 14353.0, 13734.0, 11919.0, 3425.0],   // 79 Au
    [83102.0, 14839.0, 14209.0, 12284.0, 3562.0],   // 80 Hg
    [85530.0, 15347.0, 14698.0, 12658.0, 3704.0],   // 81 Tl
    [88005.0, 15861.0, 15200.0, 13035.0, 3851.0],   // 82 Pb
    [90524.0, 16388.0, 15711.0, 13419.0, 3999.0],   // 83 Bi
    [93105.0, 16939.0, 16244.0, 13814.0, 4149.0],   // 84 Po
    [95730.0, 17493.0, 16785.0, 14214.0, 4317.0],   // 85 At
    [98404.0, 18049.0, 17337.0, 14619.0, 4482.0],   // 86 Rn
    [101_137.0, 18639.0, 17907.0, 15031.0, 4652.0], // 87 Fr
    [103_922.0, 19237.0, 18484.0, 15444.0, 4822.0], // 88 Ra
    [106_755.0, 19840.0, 19083.0, 15871.0, 5002.0], // 89 Ac
    [109_651.0, 20472.0, 19693.0, 16300.0, 5182.0], // 90 Th
    [112_601.0, 21105.0, 20314.0, 16733.0, 5367.0], // 91 Pa
    [115_606.0, 21757.0, 20948.0, 17166.0, 5548.0], // 92 U
];

/// Look up the experimental atomic subshell binding energy in keV for `(z, n, kappa)`
/// from LBNL X-Ray Data Booklet Table 1-1 ($Z = 1\text{–}92$, shells $K, L_1, L_2, L_3, M_1$).
///
/// Returns `None` for outer subshells ($n \ge 4$, $M_{2,3}$), unmeasured entries, or $Z > 92$.
pub fn experimental_binding_energy_kev(z: AtomicNumber, n: u8, kappa: i32) -> Option<f64> {
    let idx = usize::from(z.value() - 1);
    let row = BINDING_EV.get(idx)?;
    let col = match (n, kappa) {
        (1, -1) => 0,
        (2, -1) => 1,
        (2, 1) => 2,
        (2, -2) => 3,
        (3, -1) => 4,
        _ => return None,
    };
    let ev = row[col];
    if ev > 0.0 { Some(ev * 1.0e-3) } else { None }
}

/// Terms $(a, n)$ of the total atomic binding energy $B_{\text{tot}}(Z) = \sum a Z^n$ in eV.
const BINDING_TERMS_EV: [(f64, f64); 2] = [(14.4381, 2.39), (1.55468e-6, 5.35)];

/// Relativistic total atomic electron binding energy $B_{\text{tot}}(Z)$ in keV
/// (Huang, Aoyagi, Chen & Crasemann 1976 / AME2020 parameterization).
pub fn total_atomic_binding_kev(z: AtomicNumber) -> f64 {
    let zf = f64::from(z.value());
    BINDING_TERMS_EV
        .iter()
        .map(|(coefficient, power)| coefficient * zf.powf(*power))
        .sum::<f64>()
        * 1.0e-3
}

/// Mean excitation energy of the daughter atom after a $\beta^\pm$ decay, in keV:
/// $\overline{\Delta E}_{\text{ex}} = \frac{1}{2}\,\partial^2 B_{\text{tot}} / \partial Z^2$ (Bahcall 1963).
///
/// The nuclear charge changes suddenly, so the electrons still have the orbitals of the parent
/// atom, which overlap only partly with those of the daughter atom. The atom is then left with
/// shake-up and shake-off excitations. The energy is relative to the neutral daughter atom, as is a
/// decay energy from atomic masses. For tritium the exact value is 38.2 eV: 13.6 eV of excitation
/// and 24.6 eV to ionize helium. This smooth formula gives 31.4 eV.
pub fn mean_atomic_excitation_kev(z_daughter: AtomicNumber) -> f64 {
    let zf = f64::from(z_daughter.value());
    let second_derivative_ev: f64 = BINDING_TERMS_EV
        .iter()
        .map(|(coefficient, power)| coefficient * power * (power - 1.0) * zf.powf(power - 2.0))
        .sum();
    0.5 * second_derivative_ev * 1.0e-3
}

/// Atomic electron binding energy mismatch $\Delta B_{\text{atom}} = B(Z_d) - B(Z_p)$ in keV.
pub fn atomic_binding_mismatch_kev(z_parent: AtomicNumber, z_daughter: AtomicNumber) -> f64 {
    total_atomic_binding_kev(z_daughter) - total_atomic_binding_kev(z_parent)
}

#[cfg(test)]
mod tests {
    use bspc_atomic::{DhfsPotential, UniformSphereNucleus};
    use bspc_math::integrate_trapezoid;
    use bspc_types::constants::{ELECTRON_MASS_KEV, FINE_STRUCTURE_ALPHA};

    use super::*;

    #[test]
    fn experimental_binding_energies_match_lbnl_benchmarks() {
        // 25 Mn (55Fe EC daughter)
        let mn = AtomicNumber::new(25).expect("Mn");
        assert!((experimental_binding_energy_kev(mn, 1, -1).expect("K") - 6.539).abs() < 1e-6);
        assert!((experimental_binding_energy_kev(mn, 2, -1).expect("L1") - 0.7691).abs() < 1e-6);
        assert!((experimental_binding_energy_kev(mn, 2, 1).expect("L2") - 0.6499).abs() < 1e-6);
        assert!((experimental_binding_energy_kev(mn, 2, -2).expect("L3") - 0.6387).abs() < 1e-6);
        assert!((experimental_binding_energy_kev(mn, 3, -1).expect("M1") - 0.0823).abs() < 1e-6);
        assert!(experimental_binding_energy_kev(mn, 3, 1).is_none());

        // 82 Pb and 92 U
        let pb = AtomicNumber::new(82).expect("Pb");
        assert!((experimental_binding_energy_kev(pb, 1, -1).expect("Pb K") - 88.005).abs() < 1e-6);
        let u = AtomicNumber::new(92).expect("U");
        assert!((experimental_binding_energy_kev(u, 1, -1).expect("U K") - 115.606).abs() < 1e-6);

        // Unmeasured M1 for Pm (Z=61) and out-of-range Z=95 return None
        let pm = AtomicNumber::new(61).expect("Pm");
        assert!(experimental_binding_energy_kev(pm, 3, -1).is_none());
        let am = AtomicNumber::new(95).expect("Am");
        assert!(experimental_binding_energy_kev(am, 1, -1).is_none());
    }

    #[test]
    fn atomic_excitation_agrees_with_published_values_and_with_orbitals() {
        let excitation_ev =
            |z: u8| 1.0e3 * mean_atomic_excitation_kev(AtomicNumber::new(z).expect("z"));
        // Second derivative of Hayen et al., Rev. Mod. Phys. 90, 015008 (2018)
        for z in [2_u8, 7, 28, 56, 84, 95] {
            let zf = f64::from(z);
            let second_derivative = 44.2 * zf.powf(0.41) + 2.3196e-7 * zf.powf(4.45);
            assert!(
                (2.0 * excitation_ev(z) / second_derivative - 1.0).abs() < 0.08,
                "Z={z}"
            );
        }

        // The energy of the parent orbitals in the daughter atom is -alpha <1/r> for each unit of
        // charge, so half the change of alpha <1/r> between the atoms is the excitation energy.
        let attraction_ev = |z: u8| {
            let nucleus = UniformSphereNucleus::new(AtomicNumber::new(z).expect("z"), 3.0);
            let atom = DhfsPotential::solve_scf(nucleus.expect("nucleus"), 100, 1.0e-5);
            let orbitals = atom.expect("converged atom").orbitals;
            let inverse_radius = orbitals.iter().map(|(subshell, orbital)| {
                let density: Vec<f64> = (0..orbital.r_grid.len())
                    .map(|i| orbital.p_grid[i].hypot(orbital.q_grid[i]).powi(2) / orbital.r_grid[i])
                    .collect();
                let mean = integrate_trapezoid(&orbital.r_grid, &density).expect("grid");
                f64::from(subshell.electrons) * mean
            });
            inverse_radius.sum::<f64>() * FINE_STRUCTURE_ALPHA * ELECTRON_MASS_KEV * 1.0e3
        };
        let from_orbitals = 0.25 * (attraction_ev(17) - attraction_ev(15));
        assert!(
            (excitation_ev(16) / from_orbitals - 1.0).abs() < 0.03,
            "{from_orbitals}"
        );
    }

    #[test]
    fn binding_mismatch_of_nickel_and_copper() {
        let nickel = AtomicNumber::new(28).expect("Ni");
        let copper = AtomicNumber::new(29).expect("Cu");
        let mismatch_kev = atomic_binding_mismatch_kev(nickel, copper);
        assert!(
            mismatch_kev > 2.5 && mismatch_kev < 5.0,
            "dB={mismatch_kev}"
        );
    }
}
