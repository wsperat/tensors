use tensors::{
    Array2, Array3, Axis3, LinearOperator, axpy, dot, explained_variance_ratio, matmul, norm_l2,
    randomized_range_finder, thin_qr,
};

fn assert_close(left: f64, right: f64) {
    assert!(
        (left - right).abs() < 1e-9,
        "expected {left} to be close to {right}"
    );
}

#[test]
fn array2_views_are_row_major_and_strided() {
    let a = Array2::from_vec([2, 3], vec![1, 2, 3, 4, 5, 6]).unwrap();

    assert_eq!(a.shape(), [2, 3]);
    assert_eq!(a.strides(), [3, 1]);
    assert_eq!(a.as_slice(), &[1, 2, 3, 4, 5, 6]);
    assert_eq!(a.col(1).unwrap().shape(), [2, 1]);
    assert_eq!(a.col(1).unwrap()[(1, 0)], 5);

    let t = a.transpose_view();
    assert_eq!(t.shape(), [3, 2]);
    assert_eq!(t[(2, 1)], 6);
}

#[test]
fn array3_extracts_matrix_views_on_each_axis() {
    let mut a = Array3::from_fn([2, 3, 4], |i, j, k| (100 * i + 10 * j + k) as i32);

    let batch = a.matrix_at(Axis3::Axis0, 1).unwrap();
    assert_eq!(batch.shape(), [3, 4]);
    assert_eq!(batch[(2, 3)], 123);

    let space_time = a.matrix_at(Axis3::Axis1, 2).unwrap();
    assert_eq!(space_time.shape(), [2, 4]);
    assert_eq!(space_time[(1, 3)], 123);

    let mut plane = a.matrix_at_mut(Axis3::Axis2, 3).unwrap();
    plane[(1, 2)] = 777;
    assert_eq!(a[(1, 2, 3)], 777);
}

#[test]
fn level1_kernels_match_expected_values() {
    let x = [1.0, 2.0, 3.0];
    let mut y = [4.0, 5.0, 6.0];

    assert_close(dot(&x, &y).unwrap(), 32.0);
    axpy(2.0, &x, &mut y).unwrap();
    assert_eq!(y, [6.0, 9.0, 12.0]);
    assert_close(norm_l2(&[3.0, 4.0]), 5.0);
    assert_eq!(explained_variance_ratio(&[3.0, 4.0]), vec![0.36, 0.64]);
}

#[test]
fn matmul_and_transposed_views_work() {
    let a = Array2::from_vec([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = Array2::from_vec([3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();

    let c = matmul(a.view(), b.view()).unwrap();
    assert_eq!(c.shape(), [2, 2]);
    assert_close(c[(0, 0)], 58.0);
    assert_close(c[(0, 1)], 64.0);
    assert_close(c[(1, 0)], 139.0);
    assert_close(c[(1, 1)], 154.0);

    let tt = matmul(a.transpose_view(), a.view()).unwrap();
    assert_eq!(tt.shape(), [3, 3]);
    assert_close(tt[(0, 0)], 17.0);
    assert_close(tt[(2, 2)], 45.0);
}

#[test]
fn linear_operator_matvec_matches_dense_matrix() {
    let a = Array2::from_vec([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let mut y = [0.0; 2];
    a.matvec(&[1.0, 0.5, -1.0], &mut y).unwrap();
    assert_eq!(y, [-1.0, 0.5]);

    let mut z = [0.0; 3];
    a.t_matvec(&[2.0, -1.0], &mut z).unwrap();
    assert_eq!(z, [-2.0, -1.0, 0.0]);
}

#[test]
fn thin_qr_returns_orthonormal_columns() {
    let a = Array2::from_vec([3, 2], vec![1.0, 1.0, 1.0, 0.0, 0.0, 1.0]).unwrap();
    let q = thin_qr(a.view()).unwrap();
    let qtq = matmul(q.transpose_view(), q.view()).unwrap();

    assert_close(qtq[(0, 0)], 1.0);
    assert_close(qtq[(1, 1)], 1.0);
    assert_close(qtq[(0, 1)], 0.0);
    assert_close(qtq[(1, 0)], 0.0);
}

#[test]
fn randomized_range_finder_is_deterministic_for_seed() {
    let a = Array2::from_vec([3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
    let q1 = randomized_range_finder(&a, 1, 1, 0, Some(42)).unwrap();
    let q2 = randomized_range_finder(&a, 1, 1, 0, Some(42)).unwrap();

    assert_eq!(q1.shape(), [3, 2]);
    assert_eq!(q1.as_slice(), q2.as_slice());
}

#[test]
fn randomized_svd_reconstructs_rank_one_matrix() {
    let a = Array2::from_vec([3, 2], vec![3.0, 0.0, 4.0, 0.0, 0.0, 0.0]).unwrap();
    let result = tensors::randomized_svd(
        &a,
        tensors::RandomizedSvdOptions {
            rank: 1,
            oversampling: 1,
            power_iterations: 1,
            seed: Some(7),
            tolerance: None,
            compute_u: true,
            compute_vt: true,
        },
    )
    .unwrap();

    assert_eq!(result.s.len(), 1);
    assert_close(result.s[0], 5.0);

    let sigma_vt = Array2::from_fn(result.vt.shape(), |i, j| result.s[i] * result.vt[(i, j)]);
    let reconstructed = matmul(result.u.view(), sigma_vt.view()).unwrap();
    assert_close(reconstructed[(0, 0)], 3.0);
    assert_close(reconstructed[(1, 0)], 4.0);
    assert_close(reconstructed[(0, 1)], 0.0);
    assert_close(reconstructed[(1, 1)], 0.0);
}
