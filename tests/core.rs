use tensors::{
    Array2, Array3, ArrayN, Axis3, CenteredOperator, ColumnScaledOperator, CsrMatrix,
    LinearOperator, RowScaledOperator, ScratchBuffer, StandardizedOperator, Workspace,
    approx_reconstruction_error, axpy, axpy_f32, axpy_f64, batch_randomized_svd,
    center_columns_inplace, centered_rows, column_means, column_variances, dot, dot_f32, dot_f64,
    eigh_small, explained_variance_ratio, fold_view, gemm, gemm_with_workspace, matmul, norm_l2,
    norm_l2_f32, norm_l2_f64, pack_block, qr, randomized_range_finder, randomized_svd_with_error,
    reorthogonalize, row_means, row_variances, scale_columns_inplace, standardize_columns_inplace,
    standardize_rows_inplace, svd_small, thin_qr, unfold_view, unpack_block,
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
    assert_eq!(a.row(1).unwrap().as_slice(), Some(&[4, 5, 6][..]));
    assert_eq!(a.row_slice(1).unwrap(), &[4, 5, 6]);
    assert_eq!(a.col(1).unwrap().shape(), [2, 1]);
    assert_eq!(a.col(1).unwrap()[(1, 0)], 5);

    let t = a.transpose_view();
    assert_eq!(t.shape(), [3, 2]);
    assert_eq!(t[(2, 1)], 6);
    assert_eq!(t.row_stride(), 1);
    assert_eq!(t.col_stride(), 3);
    assert_eq!(t.row_slice(0).unwrap(), None);
    assert_eq!(a.to_col_major_vec(), vec![1, 4, 2, 5, 3, 6]);
    assert_eq!(t.to_row_major().as_slice(), &[1, 4, 2, 5, 3, 6]);
}

#[test]
fn mutable_array2_slices_update_backing_storage() {
    let mut a = Array2::from_vec([3, 4], (0..12).collect::<Vec<i32>>()).unwrap();

    {
        let mut row = a.row_mut(1).unwrap();
        assert_eq!(row.as_mut_slice(), Some(&mut [4, 5, 6, 7][..]));
        assert_eq!(row.row_slice_mut(0).unwrap(), Some(&mut [4, 5, 6, 7][..]));
        row[(0, 2)] = 99;
    }
    assert_eq!(a[(1, 2)], 99);

    a.row_slice_mut(2).unwrap()[1] = 88;
    assert_eq!(a[(2, 1)], 88);

    {
        let mut col = a.col_mut(3).unwrap();
        col[(2, 0)] = 55;
    }
    assert_eq!(a[(2, 3)], 55);

    {
        let mut rows = a.rows_range_mut(0, 2).unwrap();
        rows[(1, 0)] = -4;
    }
    assert_eq!(a[(1, 0)], -4);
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
fn array3_visits_matrix_slices_in_axis_order() {
    let mut a = Array3::from_fn([2, 3, 4], |i, j, k| (100 * i + 10 * j + k) as i32);
    let mut sums = Vec::new();

    a.for_each_matrix(Axis3::Axis0, |index, matrix| {
        sums.push((index, matrix.shape(), matrix[(0, 0)]));
        Ok(())
    })
    .unwrap();
    assert_eq!(sums, vec![(0, [3, 4], 0), (1, [3, 4], 100)]);

    a.for_each_matrix_mut(Axis3::Axis1, |index, mut matrix| {
        matrix[(1, 3)] = 900 + index as i32;
        Ok(())
    })
    .unwrap();

    assert_eq!(a[(1, 0, 3)], 900);
    assert_eq!(a[(1, 1, 3)], 901);
    assert_eq!(a[(1, 2, 3)], 902);
}

#[test]
fn array3_unfolds_and_folds_each_mode() {
    let a = Array3::from_fn([2, 3, 4], |i, j, k| 100 * i + 10 * j + k);

    let mode0 = a.unfold(Axis3::Axis0);
    assert_eq!(mode0.shape(), [2, 12]);
    assert_eq!(mode0[(1, 11)], 123);
    assert_eq!(
        Array3::fold(Axis3::Axis0, [2, 3, 4], mode0.view())
            .unwrap()
            .as_slice(),
        a.as_slice()
    );

    let mode1 = unfold_view(a.view(), Axis3::Axis1);
    assert_eq!(mode1.shape(), [3, 8]);
    assert_eq!(mode1[(2, 7)], 123);
    assert_eq!(
        fold_view(Axis3::Axis1, [2, 3, 4], mode1.view())
            .unwrap()
            .as_slice(),
        a.as_slice()
    );

    let mode2 = a.unfold(Axis3::Axis2);
    assert_eq!(mode2.shape(), [4, 6]);
    assert_eq!(mode2[(3, 5)], 123);
    assert_eq!(
        Array3::fold(Axis3::Axis2, [2, 3, 4], mode2.view())
            .unwrap()
            .as_slice(),
        a.as_slice()
    );

    assert!(matches!(
        Array3::fold(Axis3::Axis1, [2, 3, 4], mode0.view()),
        Err(tensors::Error::ShapeMismatch { .. })
    ));
}

#[test]
fn array3_elementwise_operations_and_reductions_work() {
    let mut a = Array3::from_vec([1, 2, 2], vec![1.0, -2.0, 3.0, -4.0]).unwrap();
    let b = Array3::from_vec([1, 2, 2], vec![2.0, 4.0, 6.0, 8.0]).unwrap();

    a.add_assign_view(b.view()).unwrap();
    assert_eq!(a.as_slice(), &[3.0, 2.0, 9.0, 4.0]);

    a.sub_assign_view(b.view()).unwrap();
    assert_eq!(a.as_slice(), &[1.0, -2.0, 3.0, -4.0]);

    a.axpy(0.5, b.view()).unwrap();
    assert_eq!(a.as_slice(), &[2.0, 0.0, 6.0, 0.0]);

    a.mul_assign_view(b.view()).unwrap();
    assert_eq!(a.as_slice(), &[4.0, 0.0, 36.0, 0.0]);

    a.div_assign_view(b.view()).unwrap();
    assert_eq!(a.as_slice(), &[2.0, 0.0, 6.0, 0.0]);

    a.zip_map_inplace(b.view(), |left, right| left - right)
        .unwrap();
    assert_eq!(a.as_slice(), &[0.0, -4.0, 0.0, -8.0]);
    assert_close(a.sum(), -12.0);
    assert_close(a.mean(), -3.0);
    assert_close(a.max_abs(), 8.0);
    assert_close(a.norm_frobenius(), (80.0_f64).sqrt());
    assert_close(a.dot(b.view()).unwrap(), -80.0);
}

#[test]
fn array3_numpy_style_elementwise_methods_do_not_mutate_inputs() {
    let a = Array3::from_vec([1, 2, 2], vec![1.0, -2.0, 3.0, -4.0]).unwrap();
    let b = Array3::from_vec([1, 2, 2], vec![2.0, 4.0, 6.0, 8.0]).unwrap();

    assert_eq!(a.add(b.view()).unwrap().as_slice(), &[3.0, 2.0, 9.0, 4.0]);
    assert_eq!(
        a.sub(b.view()).unwrap().as_slice(),
        &[-1.0, -6.0, -3.0, -12.0]
    );
    assert_eq!(
        a.mul(b.view()).unwrap().as_slice(),
        &[2.0, -8.0, 18.0, -32.0]
    );
    assert_eq!(
        a.hadamard(b.view()).unwrap().as_slice(),
        &[2.0, -8.0, 18.0, -32.0]
    );
    assert_eq!(a.div(b.view()).unwrap().as_slice(), &[0.5, -0.5, 0.5, -0.5]);
    assert_eq!(
        a.axpy_result(0.5, b.view()).unwrap().as_slice(),
        &[2.0, 0.0, 6.0, 0.0]
    );
    assert_eq!(a.scaled(2.0).as_slice(), &[2.0, -4.0, 6.0, -8.0]);

    let mut out = Array3::zeros([1, 2, 2]);
    a.mul_into(b.view(), out.view_mut()).unwrap();
    assert_eq!(out.as_slice(), &[2.0, -8.0, 18.0, -32.0]);
    a.axpy_into(0.5, b.view(), out.view_mut()).unwrap();
    assert_eq!(out.as_slice(), &[2.0, 0.0, 6.0, 0.0]);
    a.scaled_into(2.0, out.view_mut()).unwrap();
    assert_eq!(out.as_slice(), &[2.0, -4.0, 6.0, -8.0]);

    assert_eq!(a.as_slice(), &[1.0, -2.0, 3.0, -4.0]);
    assert_eq!(b.as_slice(), &[2.0, 4.0, 6.0, 8.0]);
}

#[test]
fn array3_random_fills_are_repeatable() {
    let mut a = Array3::<f64>::zeros([2, 2, 2]);
    let mut b = Array3::<f64>::zeros([2, 2, 2]);
    let mut c = Array3::<f64>::zeros([2, 2, 2]);

    a.fill_uniform(321);
    b.fill_uniform(321);
    c.fill_randn(321);

    assert_eq!(a.as_slice(), b.as_slice());
    assert!(
        a.as_slice()
            .iter()
            .all(|&value| (0.0..1.0).contains(&value))
    );
    assert_ne!(a.as_slice(), c.as_slice());
}

#[test]
fn arrayn_views_and_mutation_work() {
    let mut a = ArrayN::from_vec(vec![2, 3, 4], (0..24).collect::<Vec<i32>>()).unwrap();

    assert_eq!(a.shape(), &[2, 3, 4]);
    assert_eq!(a.strides(), &[12, 4, 1]);
    assert_eq!(a.get(&[1, 2, 3]), Some(&23));
    assert_eq!(a.get(&[1, 3, 0]), None);

    let view = a.view();
    assert_eq!(view.shape(), &[2, 3, 4]);
    assert_eq!(view.strides(), &[12, 4, 1]);
    assert!(view.is_contiguous());
    assert_eq!(view.as_slice(), Some(a.as_slice()));

    let plane = view.slice_axis(1, 2).unwrap();
    assert_eq!(plane.shape(), &[2, 4]);
    assert_eq!(plane.strides(), &[12, 1]);
    assert_eq!(plane.get(&[1, 3]), Some(&23));

    {
        let mut view_mut = a.view_mut();
        assert_eq!(view_mut.shape(), &[2, 3, 4]);
        assert_eq!(view_mut.strides(), &[12, 4, 1]);
        assert!(view_mut.is_contiguous());
        assert_eq!(view_mut.get(&[0, 1, 2]), Some(&6));
        *view_mut.get_mut(&[0, 1, 2]).unwrap() = 99;
        *view_mut
            .slice_axis_mut(0, 1)
            .unwrap()
            .get_mut(&[2, 3])
            .unwrap() = 77;
        view_mut.as_mut_slice().unwrap()[0] = -1;
    }

    assert_eq!(a.get(&[0, 1, 2]), Some(&99));
    assert_eq!(a.get(&[0, 0, 0]), Some(&-1));
    assert_eq!(a.get(&[1, 2, 3]), Some(&77));
}

#[test]
fn fallible_constructors_report_dimension_overflow() {
    assert!(matches!(
        Array2::<f64>::try_zeros([usize::MAX, 2]),
        Err(tensors::Error::DimensionTooLarge)
    ));
    assert!(matches!(
        Array3::<f64>::try_ones([usize::MAX, 2, 1]),
        Err(tensors::Error::DimensionTooLarge)
    ));
    assert!(matches!(
        ArrayN::<f64>::try_filled(vec![usize::MAX, 2], 0.0),
        Err(tensors::Error::DimensionTooLarge)
    ));

    let a = Array2::try_from_fn([2, 3], |i, j| i * 10 + j).unwrap();
    assert_eq!(a.as_slice(), &[0, 1, 2, 10, 11, 12]);

    let b = Array3::try_from_fn([1, 2, 2], |i, j, k| i + j + k).unwrap();
    assert_eq!(b.as_slice(), &[0, 1, 1, 2]);
}

#[test]
fn empty_arrays_and_views_are_well_defined() {
    let empty_rows = Array2::<f64>::zeros([0, 3]);
    assert!(empty_rows.is_empty());
    assert_eq!(empty_rows.shape(), [0, 3]);
    assert_eq!(empty_rows.view().as_slice(), Some(&[][..]));
    assert_close(empty_rows.mean(), 0.0);
    assert_close(empty_rows.max_abs(), 0.0);

    let empty_cols = Array2::<f64>::zeros([3, 0]);
    assert_eq!(empty_cols.row_slice(1).unwrap(), &[][..]);
    assert_eq!(empty_cols.view().row_slice(1).unwrap(), Some(&[][..]));

    let empty_tensor = Array3::<f64>::zeros([2, 0, 4]);
    assert!(empty_tensor.is_empty());
    assert_eq!(empty_tensor.view().as_slice(), Some(&[][..]));

    let empty_dynamic = ArrayN::<f64>::zeros(vec![2, 0, 4]);
    assert!(empty_dynamic.is_empty());
    assert_eq!(empty_dynamic.view().as_slice(), Some(&[][..]));
}

#[test]
fn invalid_axes_ranges_and_indices_return_errors() {
    let a = Array2::from_vec([2, 3], vec![1, 2, 3, 4, 5, 6]).unwrap();
    assert!(matches!(
        a.rows_range(2, 1),
        Err(tensors::Error::IndexOutOfBounds)
    ));
    assert!(matches!(
        a.cols_range(0, 4),
        Err(tensors::Error::IndexOutOfBounds)
    ));
    assert!(matches!(
        a.row_slice(2),
        Err(tensors::Error::IndexOutOfBounds)
    ));
    assert!(matches!(
        pack_block(a.view(), 1, 2, 2, 2),
        Err(tensors::Error::IndexOutOfBounds)
    ));

    let tensor = Array3::filled([2, 2, 2], 0);
    assert!(matches!(
        tensor.view().matrix_at(3, 0),
        Err(tensors::Error::AxisOutOfBounds { axis: 3, ndim: 3 })
    ));
    assert!(matches!(
        tensor.view().matrix_at(1, 2),
        Err(tensors::Error::IndexOutOfBounds)
    ));

    let dynamic = ArrayN::filled(vec![2, 2, 2], 0);
    assert!(matches!(
        dynamic.slice_axis(3, 0),
        Err(tensors::Error::AxisOutOfBounds { axis: 3, ndim: 3 })
    ));
    assert!(matches!(
        dynamic.slice_axis(1, 2),
        Err(tensors::Error::IndexOutOfBounds)
    ));
}

#[test]
fn dynamic_slicing_can_reach_rank_zero() {
    let a = ArrayN::from_vec(vec![2, 2], vec![1, 2, 3, 4]).unwrap();
    let scalar = a.slice_axis(0, 1).unwrap().slice_axis(0, 0).unwrap();

    assert_eq!(scalar.ndim(), 0);
    assert_eq!(scalar.shape(), &[] as &[usize]);
    assert_eq!(scalar.len(), 1);
    assert_eq!(scalar.get(&[]), Some(&3));
    assert!(matches!(
        scalar.slice_axis(0, 0),
        Err(tensors::Error::AxisOutOfBounds { axis: 0, ndim: 0 })
    ));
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
fn simd_level1_kernels_match_scalar_paths() {
    let x64 = (0..257)
        .map(|value| value as f64 * 0.25 - 12.0)
        .collect::<Vec<_>>();
    let mut y64 = (0..257)
        .map(|value| value as f64 * -0.5 + 7.0)
        .collect::<Vec<_>>();
    let mut expected_y64 = y64.clone();

    assert_close(dot_f64(&x64, &y64).unwrap(), dot(&x64, &y64).unwrap());
    axpy(1.75, &x64, &mut expected_y64).unwrap();
    axpy_f64(1.75, &x64, &mut y64).unwrap();
    for (actual, expected) in y64.iter().zip(&expected_y64) {
        assert_close(*actual, *expected);
    }
    assert_close(norm_l2_f64(&x64), norm_l2(&x64));

    let x32 = x64.iter().map(|&value| value as f32).collect::<Vec<_>>();
    let mut y32 = y64.iter().map(|&value| value as f32).collect::<Vec<_>>();
    let mut expected_y32 = y32.clone();

    assert!((dot_f32(&x32, &y32).unwrap() - dot(&x32, &y32).unwrap()).abs() < 1e-3);
    axpy(0.25, &x32, &mut expected_y32).unwrap();
    axpy_f32(0.25, &x32, &mut y32).unwrap();
    for (actual, expected) in y32.iter().zip(&expected_y32) {
        assert!((*actual - *expected).abs() < 1e-5);
    }
    assert!((norm_l2_f32(&x32) - norm_l2(&x32)).abs() < 1e-4);

    assert!(matches!(
        dot_f64(&x64[..3], &y64[..2]),
        Err(tensors::Error::ShapeMismatch { .. })
    ));
    assert!(matches!(
        axpy_f32(1.0, &x32[..3], &mut y32[..2]),
        Err(tensors::Error::ShapeMismatch { .. })
    ));
}

#[test]
fn array2_elementwise_operations_and_reductions_work() {
    let mut a = Array2::from_vec([2, 2], vec![1.0, -2.0, 3.0, -4.0]).unwrap();
    let b = Array2::from_vec([2, 2], vec![2.0, 4.0, 6.0, 8.0]).unwrap();

    a.add_assign_view(b.view()).unwrap();
    assert_eq!(a.as_slice(), &[3.0, 2.0, 9.0, 4.0]);

    a.sub_assign_view(b.view()).unwrap();
    assert_eq!(a.as_slice(), &[1.0, -2.0, 3.0, -4.0]);

    a.axpy(0.5, b.view()).unwrap();
    assert_eq!(a.as_slice(), &[2.0, 0.0, 6.0, 0.0]);

    a.mul_assign_view(b.view()).unwrap();
    assert_eq!(a.as_slice(), &[4.0, 0.0, 36.0, 0.0]);

    a.div_assign_view(b.view()).unwrap();
    assert_eq!(a.as_slice(), &[2.0, 0.0, 6.0, 0.0]);

    a.zip_map_inplace(b.view(), |left, right| left - right)
        .unwrap();
    assert_eq!(a.as_slice(), &[0.0, -4.0, 0.0, -8.0]);
    assert_close(a.sum(), -12.0);
    assert_close(a.mean(), -3.0);
    assert_close(a.max_abs(), 8.0);
    assert_close(a.norm_frobenius(), (80.0_f64).sqrt());
    assert_close(a.dot(b.view()).unwrap(), -80.0);
}

#[test]
fn array2_numpy_style_operations_do_not_mutate_inputs() {
    let a = Array2::from_vec([2, 2], vec![1.0, -2.0, 3.0, -4.0]).unwrap();
    let b = Array2::from_vec([2, 2], vec![2.0, 4.0, 6.0, 8.0]).unwrap();

    assert_eq!(a.add(b.view()).unwrap().as_slice(), &[3.0, 2.0, 9.0, 4.0]);
    assert_eq!(
        a.sub(b.view()).unwrap().as_slice(),
        &[-1.0, -6.0, -3.0, -12.0]
    );
    assert_eq!(
        a.mul(b.view()).unwrap().as_slice(),
        &[2.0, -8.0, 18.0, -32.0]
    );
    assert_eq!(
        a.hadamard(b.view()).unwrap().as_slice(),
        &[2.0, -8.0, 18.0, -32.0]
    );
    assert_eq!(a.div(b.view()).unwrap().as_slice(), &[0.5, -0.5, 0.5, -0.5]);
    assert_eq!(
        a.axpy_result(0.5, b.view()).unwrap().as_slice(),
        &[2.0, 0.0, 6.0, 0.0]
    );
    assert_eq!(a.scaled(2.0).as_slice(), &[2.0, -4.0, 6.0, -8.0]);

    let c = Array2::from_vec([2, 1], vec![10.0, 20.0]).unwrap();
    assert_eq!(a.matmul(c.view()).unwrap().as_slice(), &[-30.0, -50.0]);

    let mut out = Array2::zeros([2, 2]);
    a.mul_into(b.view(), out.view_mut()).unwrap();
    assert_eq!(out.as_slice(), &[2.0, -8.0, 18.0, -32.0]);
    a.axpy_into(0.5, b.view(), out.view_mut()).unwrap();
    assert_eq!(out.as_slice(), &[2.0, 0.0, 6.0, 0.0]);
    a.scaled_into(2.0, out.view_mut()).unwrap();
    assert_eq!(out.as_slice(), &[2.0, -4.0, 6.0, -8.0]);

    let mut product_out = Array2::zeros([2, 1]);
    a.matmul_into(c.view(), product_out.view_mut()).unwrap();
    assert_eq!(product_out.as_slice(), &[-30.0, -50.0]);

    assert_eq!(a.as_slice(), &[1.0, -2.0, 3.0, -4.0]);
    assert_eq!(b.as_slice(), &[2.0, 4.0, 6.0, 8.0]);
    assert_eq!(c.as_slice(), &[10.0, 20.0]);
}

#[test]
fn array2_copy_from_view_handles_strided_sources() {
    let source = Array2::from_vec([3, 4], (0..12).collect::<Vec<i32>>()).unwrap();
    let mut target = Array2::filled([3, 2], 0);

    target
        .copy_from_view(source.cols_range(1, 3).unwrap())
        .unwrap();

    assert_eq!(target.as_slice(), &[1, 2, 5, 6, 9, 10]);
}

#[test]
fn preprocessing_helpers_center_scale_and_standardize() {
    let a = Array2::from_vec([3, 2], vec![1.0, 2.0, 3.0, 6.0, 5.0, 10.0]).unwrap();
    let means = column_means(a.view());
    assert_eq!(means, vec![3.0, 6.0]);

    let variances = column_variances(a.view(), &means).unwrap();
    assert_close(variances[0], 8.0 / 3.0);
    assert_close(variances[1], 32.0 / 3.0);

    let mut centered = a.clone();
    center_columns_inplace(centered.view_mut(), &means).unwrap();
    assert_eq!(centered.as_slice(), &[-2.0, -4.0, 0.0, 0.0, 2.0, 4.0]);

    scale_columns_inplace(centered.view_mut(), &[0.5, 0.25]).unwrap();
    assert_eq!(centered.as_slice(), &[-1.0, -1.0, 0.0, 0.0, 1.0, 1.0]);

    let mut standardized = a.clone();
    let (standard_means, standard_scales) =
        standardize_columns_inplace(standardized.view_mut()).unwrap();
    assert_eq!(standard_means, means);
    assert_close(standard_scales[0], (8.0_f64 / 3.0).sqrt());
    assert_close(column_means(standardized.view())[0], 0.0);
    assert_close(column_means(standardized.view())[1], 0.0);

    let row_means = row_means(a.view());
    assert_eq!(row_means, vec![1.5, 4.5, 7.5]);
    let row_variances = row_variances(a.view(), &row_means).unwrap();
    assert_eq!(row_variances, vec![0.25, 2.25, 6.25]);

    let row_centered = centered_rows(a.view());
    assert_eq!(row_centered.as_slice(), &[-0.5, 0.5, -1.5, 1.5, -2.5, 2.5]);

    let mut row_standardized = a.clone();
    let (means, scales) = standardize_rows_inplace(row_standardized.view_mut()).unwrap();
    assert_eq!(means, row_means);
    assert_eq!(scales, vec![0.5, 1.5, 2.5]);
    assert_eq!(
        row_standardized.as_slice(),
        &[-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
    );

    let mut constant = Array2::from_vec([2, 2], vec![5.0, 5.0, 1.0, 3.0]).unwrap();
    let (means, scales) = standardize_rows_inplace(constant.view_mut()).unwrap();
    assert_eq!(means, vec![5.0, 2.0]);
    assert_eq!(scales, vec![1.0, 1.0]);
    assert_eq!(constant.as_slice(), &[0.0, 0.0, -1.0, 1.0]);
}

#[test]
fn shape_mismatch_errors_are_reported_consistently() {
    let mut a = Array2::<f64>::zeros([2, 2]);
    let b = Array2::<f64>::zeros([2, 3]);
    assert!(matches!(
        a.add_assign_view(b.view()),
        Err(tensors::Error::ShapeMismatch { .. })
    ));
    assert!(matches!(
        a.dot(b.view()),
        Err(tensors::Error::ShapeMismatch { .. })
    ));
    assert!(matches!(
        gemm(
            1.0,
            a.view(),
            false,
            b.view(),
            false,
            0.0,
            Array2::<f64>::zeros([2, 2]).view_mut()
        ),
        Err(tensors::Error::ShapeMismatch { .. })
    ));
    assert!(matches!(
        column_variances(a.view(), &[0.0]),
        Err(tensors::Error::ShapeMismatch { .. })
    ));
    assert!(matches!(
        StandardizedOperator::new(a.clone(), vec![0.0], vec![1.0])
            .matvec(&[1.0, 2.0], &mut [0.0; 2]),
        Err(tensors::Error::ShapeMismatch { .. })
    ));
}

#[test]
fn deterministic_random_fills_are_repeatable() {
    let mut a = Array2::<f64>::zeros([4, 3]);
    let mut b = Array2::<f64>::zeros([4, 3]);
    let mut c = Array2::<f64>::zeros([4, 3]);

    a.fill_uniform(123);
    b.fill_uniform(123);
    c.fill_randn(123);

    assert_eq!(a.as_slice(), b.as_slice());
    assert!(
        a.as_slice()
            .iter()
            .all(|&value| (0.0..1.0).contains(&value))
    );
    assert_ne!(a.as_slice(), c.as_slice());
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
fn packing_helpers_round_trip_strided_blocks() {
    let source = Array2::from_vec([4, 5], (0..20).collect::<Vec<i32>>()).unwrap();
    let block = pack_block(source.view(), 1, 2, 2, 3).unwrap();
    assert_eq!(block.shape(), [2, 3]);
    assert_eq!(block.as_slice(), &[7, 8, 9, 12, 13, 14]);

    let mut target = Array2::filled([4, 5], -1);
    unpack_block(block.view(), target.view_mut(), 1, 1).unwrap();
    assert_eq!(target[(1, 1)], 7);
    assert_eq!(target[(2, 3)], 14);
    assert_eq!(target[(0, 0)], -1);
}

#[test]
fn gemm_handles_transpose_beta_and_strided_views() {
    let a = Array2::from_vec([3, 4], (1..=12).map(|value| value as f64).collect()).unwrap();
    let b = Array2::from_vec([3, 4], (1..=12).rev().map(|value| value as f64).collect()).unwrap();
    let a_cols = a.cols_range(1, 4).unwrap();
    let b_cols = b.cols_range(0, 3).unwrap();
    let mut c = Array2::ones([3, 3]);

    gemm(2.0, a_cols, true, b_cols, false, 0.5, c.view_mut()).unwrap();

    for i in 0..3 {
        for j in 0..3 {
            let mut expected = 0.5;
            for p in 0..3 {
                expected += 2.0 * a_cols[(p, i)] * b_cols[(p, j)];
            }
            assert_close(c[(i, j)], expected);
        }
    }
}

#[test]
fn gemm_with_workspace_reuses_packed_buffers() {
    let a = Array2::from_fn([40, 33], |i, j| (i + j) as f64);
    let b = Array2::from_fn([33, 35], |i, j| (i * 2 + j) as f64);
    let mut c = Array2::zeros([40, 35]);
    let mut workspace = Workspace::<f64>::new();

    gemm_with_workspace(
        1.0,
        a.view(),
        false,
        b.view(),
        false,
        0.0,
        c.view_mut(),
        &mut workspace,
    )
    .unwrap();
    let first_capacity = workspace.buffer(0).capacity();

    gemm_with_workspace(
        0.5,
        a.view(),
        false,
        b.view(),
        false,
        1.0,
        c.view_mut(),
        &mut workspace,
    )
    .unwrap();

    assert!(first_capacity >= 32 * 32);
    assert_eq!(workspace.buffer(0).capacity(), first_capacity);
    let expected = (0..33).map(|p| a[(2, p)] * b[(p, 3)]).sum::<f64>() * 1.5;
    assert_close(c[(2, 3)], expected);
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
fn csr_matrix_matvec_and_linear_operator_work() {
    let sparse = CsrMatrix::from_triplets(
        [3, 4],
        &[
            (0, 0, 2.0),
            (0, 3, -1.0),
            (1, 1, 4.0),
            (2, 0, 1.0),
            (2, 2, 3.0),
        ],
    )
    .unwrap();

    assert_eq!(sparse.shape(), [3, 4]);
    assert_eq!(sparse.nnz(), 5);
    assert_eq!(sparse.row_offsets(), &[0, 2, 3, 5]);

    let mut y = [0.0; 3];
    sparse.matvec(&[1.0, 2.0, 3.0, 4.0], &mut y).unwrap();
    assert_eq!(y, [-2.0, 8.0, 10.0]);

    let mut z = [0.0; 4];
    sparse.t_matvec(&[1.0, 2.0, 3.0], &mut z).unwrap();
    assert_eq!(z, [5.0, 8.0, 9.0, -1.0]);

    let op: &dyn LinearOperator<f64> = &sparse;
    op.matvec(&[1.0, 0.0, 0.0, 1.0], &mut y).unwrap();
    assert_eq!(y, [1.0, 0.0, 1.0]);

    assert!(matches!(
        CsrMatrix::from_csr([2, 2], vec![0, 2, 1], vec![0, 1], vec![1.0, 2.0]),
        Err(tensors::Error::InvalidStride)
    ));
    assert!(matches!(
        sparse.matvec(&[1.0, 2.0], &mut y),
        Err(tensors::Error::ShapeMismatch { .. })
    ));
}

#[test]
fn lazy_preprocessing_operators_match_materialized_results() {
    let a = Array2::from_vec([2, 3], vec![1.0, 2.0, 4.0, 3.0, 6.0, 8.0]).unwrap();
    let centered = CenteredOperator::new(a.clone(), vec![2.0, 4.0, 6.0]);
    let mut y = [0.0; 2];
    centered.matvec(&[1.0, 0.0, 0.0], &mut y).unwrap();
    assert_eq!(y, [-1.0, 1.0]);

    let col_scaled = ColumnScaledOperator::new(a.clone(), vec![2.0, 0.5, 1.0]);
    col_scaled.matvec(&[1.0, 2.0, -1.0], &mut y).unwrap();
    assert_eq!(y, [0.0, 4.0]);

    let standardized =
        StandardizedOperator::new(a.clone(), vec![2.0, 4.0, 6.0], vec![1.0, 2.0, 2.0]);
    standardized.matvec(&[1.0, 2.0, -2.0], &mut y).unwrap();
    assert_eq!(y, [-1.0, 1.0]);

    let mut z = [0.0; 3];
    standardized.t_matvec(&[1.0, -1.0], &mut z).unwrap();
    assert_eq!(z, [-2.0, -2.0, -2.0]);

    let row_scaled = RowScaledOperator::new(a, vec![2.0, 0.5]);
    row_scaled.matvec(&[1.0, 0.0, -1.0], &mut y).unwrap();
    assert_eq!(y, [-6.0, -2.5]);
}

#[test]
fn workspace_reuses_scratch_buffer_capacity() {
    let mut scratch = ScratchBuffer::<f64>::new();
    scratch.zeros(8);
    let capacity = scratch.capacity();
    scratch.clear();
    scratch.zeros(4);
    assert_eq!(scratch.len(), 4);
    assert_eq!(scratch.capacity(), capacity);

    let mut workspace = Workspace::<f64>::new();
    workspace.buffer(2).zeros(3);
    assert_eq!(workspace.buffers(), 3);
    workspace.clear();
    assert_eq!(workspace.buffer(2).len(), 0);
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
fn qr_returns_basis_and_upper_coefficients() {
    let a = Array2::from_vec([3, 2], vec![1.0, 1.0, 1.0, 0.0, 0.0, 1.0]).unwrap();
    let result = qr(a.view()).unwrap();
    let reconstructed = matmul(result.q.view(), result.r.view()).unwrap();

    assert_eq!(result.q.shape(), [3, 2]);
    assert_eq!(result.r.shape(), [2, 2]);
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            assert_close(reconstructed[(i, j)], a[(i, j)]);
        }
    }
}

#[test]
fn reorthogonalize_repairs_nearly_collinear_columns() {
    let a = Array2::from_vec([3, 2], vec![1.0, 1.0, 0.0, 1e-8, 0.0, 0.0]).unwrap();
    let q = reorthogonalize(a.view()).unwrap();
    let qtq = matmul(q.transpose_view(), q.view()).unwrap();

    assert_eq!(q.shape(), [3, 2]);
    assert_close(qtq[(0, 0)], 1.0);
    assert_close(qtq[(1, 1)], 1.0);
    assert_close(qtq[(0, 1)], 0.0);
}

#[test]
fn eigh_small_solves_symmetric_eigenproblem() {
    let a = Array2::from_vec([2, 2], vec![2.0, 1.0, 1.0, 2.0]).unwrap();
    let eig = eigh_small(a.view()).unwrap();

    assert_close(eig.eigenvalues[0], 3.0);
    assert_close(eig.eigenvalues[1], 1.0);
    for col in 0..2 {
        for row in 0..2 {
            let av =
                a[(row, 0)] * eig.eigenvectors[(0, col)] + a[(row, 1)] * eig.eigenvectors[(1, col)];
            let lv = eig.eigenvalues[col] * eig.eigenvectors[(row, col)];
            assert_close(av, lv);
        }
    }
}

#[test]
fn svd_small_reconstructs_dense_projection() {
    let a = Array2::from_vec([2, 3], vec![3.0, 0.0, 0.0, 0.0, 4.0, 0.0]).unwrap();
    let svd = svd_small(a.view()).unwrap();

    assert_eq!(svd.s.len(), 2);
    assert_close(svd.s[0], 4.0);
    assert_close(svd.s[1], 3.0);
    let error = approx_reconstruction_error(a.view(), svd.u.view(), &svd.s, svd.vt.view()).unwrap();
    assert_close(error, 0.0);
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

    let error = approx_reconstruction_error(a.view(), result.u.view(), &result.s, result.vt.view())
        .unwrap();
    assert_close(error, 0.0);
}

#[test]
fn randomized_svd_handles_rank_two_and_tolerance() {
    let a = Array2::from_vec(
        [4, 3],
        vec![3.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    .unwrap();
    let (result, error) = randomized_svd_with_error(
        a.view(),
        tensors::RandomizedSvdOptions {
            rank: 2,
            oversampling: 1,
            power_iterations: 1,
            seed: Some(99),
            tolerance: Some(1e-9),
            compute_u: true,
            compute_vt: true,
        },
    )
    .unwrap();

    assert_eq!(result.s.len(), 2);
    assert_close(result.s[0], 3.0);
    assert_close(result.s[1], 2.0);
    assert_close(error, 0.0);

    let too_strict = randomized_svd_with_error(
        a.view(),
        tensors::RandomizedSvdOptions {
            rank: 1,
            oversampling: 0,
            power_iterations: 0,
            seed: Some(99),
            tolerance: Some(1e-12),
            compute_u: false,
            compute_vt: false,
        },
    );
    assert!(matches!(too_strict, Err(tensors::Error::NotConverged)));
}

#[test]
fn randomized_svd_can_return_singular_values_only() {
    let a = Array2::from_vec([3, 2], vec![3.0, 0.0, 4.0, 0.0, 0.0, 0.0]).unwrap();
    let result = tensors::randomized_svd(
        &a,
        tensors::RandomizedSvdOptions {
            rank: 1,
            oversampling: 1,
            power_iterations: 1,
            seed: Some(7),
            tolerance: None,
            compute_u: false,
            compute_vt: false,
        },
    )
    .unwrap();

    assert_eq!(result.s, vec![5.0]);
    assert_eq!(result.u.shape(), [0, 0]);
    assert_eq!(result.vt.shape(), [0, 0]);
}

#[test]
fn randomized_svd_rejects_invalid_ranks_and_vector_flags_work() {
    let a = Array2::from_vec([3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();

    assert!(matches!(
        tensors::randomized_svd(
            &a,
            tensors::RandomizedSvdOptions {
                rank: 0,
                ..tensors::RandomizedSvdOptions::default()
            }
        ),
        Err(tensors::Error::RankTooLarge {
            requested: 0,
            max: 2
        })
    ));
    assert!(matches!(
        tensors::randomized_svd(
            &a,
            tensors::RandomizedSvdOptions {
                rank: 3,
                ..tensors::RandomizedSvdOptions::default()
            }
        ),
        Err(tensors::Error::RankTooLarge {
            requested: 3,
            max: 2
        })
    ));

    let (u_only, error) = randomized_svd_with_error(
        a.view(),
        tensors::RandomizedSvdOptions {
            rank: 2,
            oversampling: 0,
            power_iterations: 1,
            seed: Some(12),
            tolerance: None,
            compute_u: true,
            compute_vt: false,
        },
    )
    .unwrap();
    assert_eq!(u_only.u.shape(), [3, 2]);
    assert_eq!(u_only.vt.shape(), [0, 0]);
    assert!(error >= 0.0);

    let (vt_only, _) = randomized_svd_with_error(
        a.view(),
        tensors::RandomizedSvdOptions {
            compute_u: false,
            compute_vt: true,
            rank: 2,
            oversampling: 0,
            power_iterations: 1,
            seed: Some(12),
            tolerance: None,
        },
    )
    .unwrap();
    assert_eq!(vt_only.u.shape(), [0, 0]);
    assert_eq!(vt_only.vt.shape(), [2, 2]);
}

#[test]
fn batch_randomized_svd_runs_over_tensor_slices() {
    let a = Array3::from_vec(
        [2, 3, 2],
        vec![3.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 12.0, 0.0, 0.0],
    )
    .unwrap();

    let results = batch_randomized_svd(
        a.view(),
        Axis3::Axis0,
        tensors::RandomizedSvdOptions {
            rank: 1,
            oversampling: 1,
            power_iterations: 1,
            seed: Some(11),
            tolerance: None,
            compute_u: true,
            compute_vt: true,
        },
    )
    .unwrap();

    assert_eq!(results.len(), 2);
    assert_close(results[0].s[0], 5.0);
    assert_close(results[1].s[0], 13.0);
}

#[test]
fn parallel_batch_randomized_svd_matches_sequential_order() {
    let a = Array3::from_fn([4, 3, 2], |batch, row, col| {
        if col == 0 && row < 2 {
            (batch + row + 1) as f64
        } else if col == 1 && row == 2 {
            (batch + 2) as f64
        } else {
            0.0
        }
    });
    let options = tensors::RandomizedSvdOptions {
        rank: 1,
        oversampling: 1,
        power_iterations: 1,
        seed: Some(44),
        tolerance: None,
        compute_u: true,
        compute_vt: true,
    };

    let sequential = batch_randomized_svd(a.view(), Axis3::Axis0, options.clone()).unwrap();
    let parallel = tensors::batch_randomized_svd_parallel(a.view(), Axis3::Axis0, options).unwrap();

    assert_eq!(parallel.len(), sequential.len());
    for (parallel_result, sequential_result) in parallel.iter().zip(&sequential) {
        assert_close(parallel_result.s[0], sequential_result.s[0]);
        assert_eq!(parallel_result.u.shape(), sequential_result.u.shape());
        assert_eq!(parallel_result.vt.shape(), sequential_result.vt.shape());
    }
}
