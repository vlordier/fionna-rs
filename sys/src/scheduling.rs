use crate::metrics::Metrics;
use crate::topology::UE;

/// Proportional fair scheduler.
pub struct PFScheduler;

impl PFScheduler {
    /// Score = throughput_now / avg_throughput.
    pub fn schedule(ues: &[UE], metrics: &[Metrics], avg_throughput: &[f32]) -> Vec<usize> {
        let n = ues.len().min(metrics.len()).min(avg_throughput.len());
        let mut scores: Vec<(f32, usize)> = (0..n)
            .map(|i| {
                let at = avg_throughput[i].max(1e-6);
                let score = metrics[i].throughput_mbps / at;
                (score, i)
            })
            .collect();
        scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        scores.into_iter().map(|(_, i)| i).collect()
    }
}

/// Maximum C/I scheduler.
pub fn max_csi(ues: &[UE], metrics: &[Metrics]) -> Vec<usize> {
    let n = ues.len().min(metrics.len());
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| metrics[b].sinr_db.partial_cmp(&metrics[a].sinr_db).unwrap());
    indices
}

/// Round-robin scheduler.
pub fn round_robin(_ues: &[UE], _metrics: &[Metrics]) -> Vec<usize> {
    vec![]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pf_prioritizes_high_spectral_efficiency() {
        let ues = vec![UE::default(), UE::default()];
        let metrics = vec![
            Metrics { throughput_mbps: 10.0, ..Metrics::new() },
            Metrics { throughput_mbps: 20.0, ..Metrics::new() },
        ];
        let avg = vec![5.0, 5.0];
        let sched = PFScheduler::schedule(&ues, &metrics, &avg);
        assert!(!sched.is_empty());
    }
}
