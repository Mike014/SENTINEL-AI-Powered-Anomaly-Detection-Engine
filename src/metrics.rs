use serde::Serialize;
use sysinfo::System;
use std::time::{SystemTime, UNIX_EPOCH};

// Serialize
#[derive(Serialize, Clone)]
pub struct MetricsSnapshot {
    pub timestamp_ms: u128,
    pub cpu_usage_pct: f32,
    pub ram_used_mb: u64,
    pub ram_total_mb: u64,
    pub ram_usage_pct: f32,
}

// pub -> public
pub fn collect_snapshot(sys: &System) -> Result<MetricsSnapshot, Box<dyn std::error::Error>> {
    let timestamp_ms = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();

    let ram_used_mb = sys.used_memory() / 1024 / 1024;
    let ram_total_mb = sys.total_memory() / 1024 / 1024;

    let ram_usage_pct = if ram_total_mb > 0 {
        (ram_used_mb as f32 / ram_total_mb as f32) * 100.0
    } else {
        0.0
    };

    Ok(MetricsSnapshot {
        timestamp_ms,
        cpu_usage_pct: sys.global_cpu_usage(),
        ram_used_mb,
        ram_total_mb,
        ram_usage_pct,
    })
}