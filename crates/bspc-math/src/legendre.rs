//! Legendre polynomials.

/// $P_\ell(x)$ and its derivative $P_\ell'(x)$ for $\ell = 0, 1, \dots, N - 1$.
pub fn legendre_with_derivatives<const N: usize>(x: f64) -> [(f64, f64); N] {
    let mut table = [(1.0, 0.0); N];
    for l in 1..N {
        // P_(-1) has the factor zero, so any value will do for l = 1.
        let (previous, before) = (table[l - 1], table[l.saturating_sub(2)]);
        let order = l as f64;
        table[l] = (
            ((2.0 * order - 1.0) * x * previous.0 - (order - 1.0) * before.0) / order,
            before.1 + (2.0 * order - 1.0) * previous.0,
        );
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_matches_the_explicit_polynomials() {
        let x = 0.3_f64;
        let table = legendre_with_derivatives::<4>(x);
        let expected = [
            (1.0, 0.0),
            (x, 1.0),
            (1.5 * x * x - 0.5, 3.0 * x),
            (2.5 * x.powi(3) - 1.5 * x, 7.5 * x * x - 1.5),
        ];
        for (value, expected) in table.iter().zip(expected) {
            assert!((value.0 - expected.0).abs() < 1e-15);
            assert!((value.1 - expected.1).abs() < 1e-15);
        }
    }
}
