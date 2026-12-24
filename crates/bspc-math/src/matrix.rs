//! Small dense matrices.

/// Invert a square matrix with a dominant diagonal, by Gauss-Jordan elimination without pivoting.
///
/// A matrix of overlaps between two almost equal sets of orbitals has this form.
pub fn invert_diagonally_dominant(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let size = matrix.len();
    let mut reduced = matrix.to_vec();
    let mut inverse = vec![vec![0.0; size]; size];
    for (i, row) in inverse.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for pivot in 0..size {
        let scale = 1.0 / reduced[pivot][pivot];
        for col in 0..size {
            reduced[pivot][col] *= scale;
            inverse[pivot][col] *= scale;
        }
        for row in (0..size).filter(|&row| row != pivot) {
            let factor = reduced[row][pivot];
            for col in 0..size {
                reduced[row][col] -= factor * reduced[pivot][col];
                inverse[row][col] -= factor * inverse[pivot][col];
            }
        }
    }
    inverse
}

#[cfg(test)]
mod tests {
    use super::invert_diagonally_dominant;

    #[test]
    fn inverse_times_matrix_is_the_identity() {
        let matrix = vec![
            vec![1.0, 0.1, -0.2],
            vec![0.05, 0.9, 0.1],
            vec![-0.1, 0.02, 1.1],
        ];
        let inverse = invert_diagonally_dominant(&matrix);
        for (i, inverse_row) in inverse.iter().enumerate() {
            for j in 0..matrix.len() {
                let product: f64 = inverse_row.iter().zip(&matrix).map(|(x, m)| x * m[j]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((product - expected).abs() < 1e-14);
            }
        }
        assert_eq!(invert_diagonally_dominant(&[]).len(), 0);
    }
}
