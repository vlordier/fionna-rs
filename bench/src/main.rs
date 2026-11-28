//! GPU vs CPU benchmark binary.
//!
//! Run: cargo run -p fionna-bench --release --bin gpu-bench

#[tokio::main]
async fn main() {
    fionna_bench::gpu_bench::run_all_benchmarks().await;
}
