use serde::Serialize;
use std::fs;
use std::io::Write;
use std::path::Path;

// Import
use crate::metrics::MetricsSnapshot;

// pub -> public
pub fn write_atomic<T: Serialize>(
    data: &T,
    tmp_path: &str,
    final_path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let json = serde_json::to_string_pretty(data)?;
    let mut file = fs::File::create(tmp_path)?;
    file.write_all(json.as_bytes())?;
    drop(file);
    fs::rename(tmp_path, final_path)?;
    Ok(())
}

// pub -> public
pub fn append_to_csv(
    snapshot: &MetricsSnapshot,
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let file_exists = Path::new(path).exists();

    let mut file = fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?;

    if !file_exists {
        writeln!(file, "timestamp_ms,cpu_usage_pct,ram_used_mb,ram_total_mb,ram_usage_pct")?;
    }

    writeln!(
        file,
        "{},{},{},{},{}",
        snapshot.timestamp_ms,
        snapshot.cpu_usage_pct,
        snapshot.ram_used_mb,
        snapshot.ram_total_mb,
        snapshot.ram_usage_pct
    )?;

    Ok(())
}