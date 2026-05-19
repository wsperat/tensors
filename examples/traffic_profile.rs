use std::env;
use std::time::{Duration, Instant};

use tensors::{
    Array2, Array3, Axis3, LinearOperator, RandomizedSvdOptions, StandardizedOperator, Workspace,
    batch_randomized_svd, column_means, column_variances, gemm_with_workspace,
    randomized_svd_with_error, standardize_columns_inplace,
};

const FIVE_MINUTE_INTERVALS_PER_DAY: usize = 288;
const FIFTEEN_MINUTE_INTERVALS_PER_DAY: usize = 96;

#[derive(Clone, Copy)]
struct Profile {
    name: &'static str,
    sensors: usize,
    days: usize,
    intervals_per_day: usize,
    window_days: usize,
    rank: usize,
    run_batch_svd: bool,
}

fn main() -> tensors::Result<()> {
    let profile = profile_from_args();
    println!(
        "profile={} sensors={} days={} window_days={} intervals_per_day={}",
        profile.name, profile.sensors, profile.days, profile.window_days, profile.intervals_per_day
    );
    println!(
        "full_tensor_estimate={} window_estimate={}",
        format_bytes(elements(profile.sensors, profile.days, profile.intervals_per_day) * 8),
        format_bytes(
            elements(
                profile.sensors,
                profile.window_days,
                profile.intervals_per_day
            ) * 8
        ),
    );

    let mut workspace = Workspace::new();
    let mut total_error = 0.0;
    let mut windows = 0usize;

    for start_day in (0..profile.days).step_by(profile.window_days) {
        let days = profile.window_days.min(profile.days - start_day);
        println!("\nwindow day {}..{}", start_day, start_day + days);

        let tensor = time("build window tensor", || {
            Array3::from_fn(
                [days, profile.sensors, profile.intervals_per_day],
                |day, sensor, interval| {
                    traffic_speed(start_day + day, sensor, interval, profile.intervals_per_day)
                },
            )
        });

        let dense_days = time("pack sensor-time by day matrix", || {
            Array2::from_fn(
                [profile.sensors * profile.intervals_per_day, days],
                |row, day| {
                    let sensor = row / profile.intervals_per_day;
                    let interval = row % profile.intervals_per_day;
                    tensor[(day, sensor, interval)]
                },
            )
        });

        let mut standardized = dense_days.clone();
        time_result("standardize sensor-time columns", || {
            standardize_columns_inplace(standardized.view_mut()).map(|_| ())
        })?;

        let sketch_cols = (profile.rank + 4).min(days.max(1));
        let omega = Array2::from_fn([days, sketch_cols], |i, j| {
            (((start_day + i + 1) * (j + 3)) as f64).sin()
        });
        let mut projected =
            Array2::zeros([profile.sensors * profile.intervals_per_day, sketch_cols]);
        time_result("workspace-backed Y = A Omega", || {
            gemm_with_workspace(
                1.0,
                standardized.view(),
                false,
                omega.view(),
                false,
                0.0,
                projected.view_mut(),
                &mut workspace,
            )
        })?;

        let means = column_means(dense_days.view());
        let scales = column_variances(dense_days.view(), &means)?
            .into_iter()
            .map(|variance| {
                let scale = variance.sqrt();
                if scale == 0.0 { 1.0 } else { scale }
            })
            .collect::<Vec<_>>();
        let standardized_operator = StandardizedOperator::new(dense_days.clone(), means, scales);
        let query = vec![1.0 / days as f64; days];
        let mut response = vec![0.0; profile.sensors * profile.intervals_per_day];
        time_result("lazy standardized matvec", || {
            standardized_operator.matvec(&query, &mut response)
        })?;

        let rank = profile.rank.min(days.max(1));
        let svd_options = RandomizedSvdOptions {
            rank,
            oversampling: 4,
            power_iterations: 1,
            seed: Some(42 + start_day as u64),
            tolerance: None,
            compute_u: false,
            compute_vt: false,
        };
        let (_, error) = time_result("randomized SVD on window matrix", || {
            randomized_svd_with_error(standardized.view(), svd_options)
        })?;
        println!("  reconstruction_error={error:.6}");
        total_error += error;

        if profile.run_batch_svd {
            let batch_options = RandomizedSvdOptions {
                rank: profile
                    .rank
                    .min(profile.sensors.min(profile.intervals_per_day)),
                oversampling: 4,
                power_iterations: 1,
                seed: Some(7 + start_day as u64),
                tolerance: None,
                compute_u: false,
                compute_vt: false,
            };
            let batch = time_result("batch SVD over daily matrices", || {
                batch_randomized_svd(tensor.view(), Axis3::Axis0, batch_options)
            })?;
            println!("  slices={} first_sigma={:.6}", batch.len(), batch[0].s[0]);
        }

        windows += 1;
    }

    println!(
        "\nsummary windows={} mean_reconstruction_error={:.6}",
        windows,
        total_error / windows as f64
    );
    Ok(())
}

fn profile_from_args() -> Profile {
    let name = env::args().nth(1).unwrap_or_else(|| "smoke".to_owned());
    match name.as_str() {
        "city-month" => Profile {
            name: "city-month",
            sensors: 228,
            days: 30,
            intervals_per_day: FIVE_MINUTE_INTERVALS_PER_DAY,
            window_days: 7,
            rank: 6,
            run_batch_svd: true,
        },
        "metro-quarter" => Profile {
            name: "metro-quarter",
            sensors: 1_200,
            days: 90,
            intervals_per_day: FIVE_MINUTE_INTERVALS_PER_DAY,
            window_days: 7,
            rank: 8,
            run_batch_svd: false,
        },
        "country-year" => Profile {
            name: "country-year",
            sensors: 5_000,
            days: 365,
            intervals_per_day: FIVE_MINUTE_INTERVALS_PER_DAY,
            window_days: 3,
            rank: 8,
            run_batch_svd: false,
        },
        "qatar-two-month" => Profile {
            name: "qatar-two-month",
            sensors: 14_500,
            days: 60,
            intervals_per_day: FIFTEEN_MINUTE_INTERVALS_PER_DAY,
            window_days: 3,
            rank: 8,
            run_batch_svd: false,
        },
        _ => Profile {
            name: "smoke",
            sensors: 64,
            days: 6,
            intervals_per_day: FIVE_MINUTE_INTERVALS_PER_DAY,
            window_days: 3,
            rank: 3,
            run_batch_svd: true,
        },
    }
}

fn elements(sensors: usize, days: usize, intervals_per_day: usize) -> usize {
    sensors * intervals_per_day * days
}

fn traffic_speed(day: usize, sensor: usize, interval: usize, intervals_per_day: usize) -> f64 {
    let day_factor = 1.0 + 0.04 * (day as f64 / 2.0).sin();
    let sensor_factor = 4.0 * (sensor as f64 / 17.0).sin() + 2.0 * (sensor as f64 / 41.0).cos();
    let minute = interval as f64 * 24.0 * 60.0 / intervals_per_day as f64;
    let morning = rush_hour(minute, 8.0 * 60.0, 85.0);
    let evening = rush_hour(minute, 17.5 * 60.0, 110.0);
    let daily_wave =
        3.0 * (interval as f64 / intervals_per_day as f64 * std::f64::consts::TAU).sin();
    63.0 + sensor_factor + daily_wave - day_factor * (18.0 * morning + 22.0 * evening)
}

fn rush_hour(minute: f64, center: f64, width: f64) -> f64 {
    let z = (minute - center) / width;
    (-0.5 * z * z).exp()
}

fn time<T>(label: &str, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let value = f();
    print_elapsed(label, start.elapsed());
    value
}

fn time_result<T>(label: &str, f: impl FnOnce() -> tensors::Result<T>) -> tensors::Result<T> {
    let start = Instant::now();
    let value = f();
    print_elapsed(label, start.elapsed());
    value
}

fn print_elapsed(label: &str, elapsed: Duration) {
    println!("{label:<45} {:>10.3} ms", elapsed.as_secs_f64() * 1_000.0);
}

fn format_bytes(bytes: usize) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else {
        format!("{:.2} MiB", bytes as f64 / MIB)
    }
}
