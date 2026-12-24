//! Independent values of the first-forbidden shape factor.
//!
//! They are the V-A Hamiltonian summed over the spin directions of all four particles on a grid in
//! $r$ and $\theta$, with no multipole expansion. The program for them uses `SciPy` and shares no
//! code with this crate.

use bspc_types::DecayMode;

/// One transition between oscillator states with the length parameter $R / 2.2$, in the field of a
/// uniformly charged sphere with the radius $R$.
pub(super) struct Reference {
    pub z: u8,
    pub mode: DecayMode,
    pub radius_fm: f64,
    pub w0: f64,
    /// Energy of the nucleon states without Coulomb energy and nucleon masses.
    pub strong_energy: f64,
    /// $(n_r, \ell, 2j)$ of the initial and the final state.
    pub orbitals: [(u8, u8, u8); 2],
    /// $W$, and $C(W)$ for the ranks 0, 1, 2.
    pub values: [(f64, [f64; 3]); 3],
}

pub(super) const REFERENCES: [Reference; 12] = [
    Reference {
        z: 40,
        mode: DecayMode::BetaMinus,
        radius_fm: 5.8,
        w0: 5.0,
        strong_energy: 20.0,
        orbitals: [(0, 1, 1), (1, 0, 1)],
        values: [
            (1.3, [3.213e-02, 1.183e-02, 0.0]),
            (3.0, [3.251e-02, 1.472e-02, 0.0]),
            (4.7, [3.256e-02, 1.784e-02, 0.0]),
        ],
    },
    Reference {
        z: 40,
        mode: DecayMode::BetaMinus,
        radius_fm: 5.8,
        w0: 5.0,
        strong_energy: 20.0,
        orbitals: [(0, 1, 3), (0, 2, 3)],
        values: [
            (1.3, [8.449e-02, 6.257e-03, 1.184e-04]),
            (3.0, [8.542e-02, 9.326e-03, 9.347e-05]),
            (4.7, [8.553e-02, 1.285e-02, 1.639e-04]),
        ],
    },
    Reference {
        z: 40,
        mode: DecayMode::BetaMinus,
        radius_fm: 5.8,
        w0: 5.0,
        strong_energy: 20.0,
        orbitals: [(0, 4, 9), (0, 5, 9)],
        values: [
            (1.3, [1.634e-01, 1.249e-02, 2.991e-04]),
            (3.0, [1.650e-01, 1.875e-02, 2.384e-04]),
            (4.7, [1.649e-01, 2.589e-02, 4.211e-04]),
        ],
    },
    Reference {
        z: 40,
        mode: DecayMode::BetaMinus,
        radius_fm: 5.8,
        w0: 5.0,
        strong_energy: 20.0,
        orbitals: [(0, 1, 1), (0, 2, 5)],
        values: [
            (1.3, [0.0, 0.0, 1.466e-03]),
            (3.0, [0.0, 0.0, 1.149e-03]),
            (4.7, [0.0, 0.0, 2.004e-03]),
        ],
    },
    Reference {
        z: 83,
        mode: DecayMode::BetaMinus,
        radius_fm: 7.1,
        w0: 3.3,
        strong_energy: 38.0,
        orbitals: [(0, 1, 1), (1, 0, 1)],
        values: [
            (1.3, [4.821e-02, 6.290e-02, 0.0]),
            (2.15, [4.844e-02, 6.625e-02, 0.0]),
            (3.0, [4.846e-02, 6.953e-02, 0.0]),
        ],
    },
    Reference {
        z: 83,
        mode: DecayMode::BetaMinus,
        radius_fm: 7.1,
        w0: 3.3,
        strong_energy: 38.0,
        orbitals: [(0, 1, 3), (0, 2, 3)],
        values: [
            (1.3, [1.322e-01, 2.757e-02, 5.071e-05]),
            (2.15, [1.328e-01, 3.135e-02, 4.217e-05]),
            (3.0, [1.329e-01, 3.507e-02, 6.445e-05]),
        ],
    },
    Reference {
        z: 83,
        mode: DecayMode::BetaMinus,
        radius_fm: 7.1,
        w0: 3.3,
        strong_energy: 38.0,
        orbitals: [(0, 4, 9), (0, 5, 9)],
        values: [
            (1.3, [2.258e-01, 5.882e-02, 1.172e-04]),
            (2.15, [2.265e-01, 6.616e-02, 1.006e-04]),
            (3.0, [2.261e-01, 7.332e-02, 1.569e-04]),
        ],
    },
    Reference {
        z: 83,
        mode: DecayMode::BetaMinus,
        radius_fm: 7.1,
        w0: 3.3,
        strong_energy: 38.0,
        orbitals: [(0, 1, 1), (0, 2, 5)],
        values: [
            (1.3, [0.0, 0.0, 6.378e-04]),
            (2.15, [0.0, 0.0, 5.246e-04]),
            (3.0, [0.0, 0.0, 7.955e-04]),
        ],
    },
    Reference {
        z: 40,
        mode: DecayMode::BetaPlus,
        radius_fm: 5.8,
        w0: 5.0,
        strong_energy: -20.0,
        orbitals: [(0, 1, 1), (1, 0, 1)],
        values: [
            (1.3, [2.207e-03, 1.543e-03, 0.0]),
            (3.0, [2.322e-03, 5.960e-04, 0.0]),
            (4.7, [2.353e-03, 1.340e-04, 0.0]),
        ],
    },
    Reference {
        z: 40,
        mode: DecayMode::BetaPlus,
        radius_fm: 5.8,
        w0: 5.0,
        strong_energy: -20.0,
        orbitals: [(0, 1, 3), (0, 2, 3)],
        values: [
            (1.3, [4.217e-03, 2.917e-02, 1.259e-04]),
            (3.0, [4.488e-03, 2.351e-02, 9.663e-05]),
            (4.7, [4.572e-03, 1.893e-02, 1.644e-04]),
        ],
    },
    Reference {
        z: 40,
        mode: DecayMode::BetaPlus,
        radius_fm: 5.8,
        w0: 5.0,
        strong_energy: -20.0,
        orbitals: [(0, 4, 9), (0, 5, 9)],
        values: [
            (1.3, [1.364e-02, 3.715e-02, 3.336e-04]),
            (3.0, [1.440e-02, 2.803e-02, 2.563e-04]),
            (4.7, [1.468e-02, 2.097e-02, 4.368e-04]),
        ],
    },
    Reference {
        z: 40,
        mode: DecayMode::BetaPlus,
        radius_fm: 5.8,
        w0: 5.0,
        strong_energy: -20.0,
        orbitals: [(0, 1, 1), (0, 2, 5)],
        values: [
            (1.3, [0.0, 0.0, 1.467e-03]),
            (3.0, [0.0, 0.0, 1.137e-03]),
            (4.7, [0.0, 0.0, 1.942e-03]),
        ],
    },
];
