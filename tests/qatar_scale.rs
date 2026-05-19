use tensors::{Array2, Array3, column_means, column_variances, standardize_columns_inplace};

const QATAR_LANE_KM_SERIES: usize = 14_500;
const DAYS: usize = 60;
const FIFTEEN_MINUTE_INTERVALS_PER_DAY: usize = 96;

#[test]
#[ignore = "allocates a Qatar-scale 14_500 x 60 x 96 f64 tensor"]
fn qatar_two_month_tensor_at_15_minute_resolution_is_operable() {
    let tensor = Array3::from_fn(
        [DAYS, QATAR_LANE_KM_SERIES, FIFTEEN_MINUTE_INTERVALS_PER_DAY],
        traffic_speed,
    );

    assert_eq!(
        tensor.shape(),
        [DAYS, QATAR_LANE_KM_SERIES, FIFTEEN_MINUTE_INTERVALS_PER_DAY,]
    );
    assert_eq!(
        tensor.len(),
        DAYS * QATAR_LANE_KM_SERIES * FIFTEEN_MINUTE_INTERVALS_PER_DAY
    );

    let first_day = tensor.matrix_at(tensors::Axis3::Axis0, 0).unwrap();
    assert_eq!(
        first_day.shape(),
        [QATAR_LANE_KM_SERIES, FIFTEEN_MINUTE_INTERVALS_PER_DAY]
    );
    assert!(first_day[(0, 0)].is_finite());
    assert!(first_day[(QATAR_LANE_KM_SERIES - 1, 95)].is_finite());

    let mut daily_matrix = Array2::from_fn(
        [QATAR_LANE_KM_SERIES, FIFTEEN_MINUTE_INTERVALS_PER_DAY],
        |sensor, interval| first_day[(sensor, interval)],
    );
    let means = column_means(daily_matrix.view());
    let variances = column_variances(daily_matrix.view(), &means).unwrap();
    standardize_columns_inplace(daily_matrix.view_mut()).unwrap();

    assert_eq!(means.len(), FIFTEEN_MINUTE_INTERVALS_PER_DAY);
    assert_eq!(variances.len(), FIFTEEN_MINUTE_INTERVALS_PER_DAY);
    assert!(daily_matrix[(QATAR_LANE_KM_SERIES / 2, 48)].is_finite());
}

fn traffic_speed(day: usize, sensor: usize, interval: usize) -> f64 {
    let day_factor = 1.0 + 0.04 * (day as f64 / 2.0).sin();
    let sensor_factor = 4.0 * (sensor as f64 / 17.0).sin() + 2.0 * (sensor as f64 / 41.0).cos();
    let minute = interval as f64 * 15.0;
    let morning = rush_hour(minute, 8.0 * 60.0, 85.0);
    let evening = rush_hour(minute, 17.5 * 60.0, 110.0);
    let daily_wave = 3.0
        * (interval as f64 / FIFTEEN_MINUTE_INTERVALS_PER_DAY as f64 * std::f64::consts::TAU).sin();
    63.0 + sensor_factor + daily_wave - day_factor * (18.0 * morning + 22.0 * evening)
}

fn rush_hour(minute: f64, center: f64, width: f64) -> f64 {
    let z = (minute - center) / width;
    (-0.5 * z * z).exp()
}
