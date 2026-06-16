use sysinfo::System;
use serde::Serialize;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use std::sync::{Arc, Mutex};
use std::collections::VecDeque;
use std::fs;
use std::io::Write;

const BUFFER_CAPACITY: usize = 60;

#[derive(Serialize, Clone)]
struct MetricsSnapshot {
    timestamp_ms: u128,
    cpu_usage_pct: f32,
    ram_used_mb: u64,
    ram_total_mb: u64,
    ram_usage_pct: f32,
}

fn write_atomic<T: Serialize>(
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

fn collect_snapshot(sys: &System) -> Result<MetricsSnapshot, Box<dyn std::error::Error>> {
    let timestamp_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_millis();

    let ram_used_mb   = sys.used_memory() / 1024 / 1024;
    let ram_total_mb  = sys.total_memory() / 1024 / 1024;

    // Protezione divisione per zero — caso improbabile ma corretto da gestire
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

fn main() {
    let mut sys = System::new_all();

    let buffer: Arc<Mutex<VecDeque<MetricsSnapshot>>> =
        Arc::new(Mutex::new(VecDeque::with_capacity(BUFFER_CAPACITY)));

    let buffer_writer = Arc::clone(&buffer);

    let collector = thread::spawn(move || {
        println!("Sentinel Collector avviato. Campionamento ogni 1 secondo.");
        println!("Premi Ctrl+C per fermare.\n");

        loop {
            sys.refresh_cpu_usage();
            sys.refresh_memory();

            let snapshot = match collect_snapshot(&sys) {
                Ok(s)  => s,
                Err(e) => {
                    eprintln!("[ERROR] collect_snapshot fallito: {}", e);
                    thread::sleep(Duration::from_secs(1));
                    continue; // salta questo ciclo, riprova al prossimo
                }
            };

            let buffer_snapshot: Vec<MetricsSnapshot> = {
                let mut buf = match buffer_writer.lock() {
                    Ok(b)  => b,
                    Err(e) => {
                        eprintln!("[ERROR] lock buffer fallito: {}", e);
                        thread::sleep(Duration::from_secs(1));
                        continue;
                    }
                };

                if buf.len() >= BUFFER_CAPACITY {
                    buf.pop_front();
                }
                buf.push_back(snapshot.clone());

                println!(
                    "Buffer [{}/{}] | CPU: {:.1}% | RAM: {:.1}%",
                    buf.len(),
                    BUFFER_CAPACITY,
                    snapshot.cpu_usage_pct,
                    snapshot.ram_usage_pct
                );

                buf.iter().cloned().collect()
            };

            if let Err(e) = write_atomic(
                &snapshot,
                "sentinel_latest.tmp",
                "sentinel_latest.json",
            ) {
                eprintln!("[ERROR] scrittura sentinel_latest fallita: {}", e);
            }

            if let Err(e) = write_atomic(
                &buffer_snapshot,
                "sentinel_buffer.tmp",
                "sentinel_buffer.json",
            ) {
                eprintln!("[ERROR] scrittura sentinel_buffer fallita: {}", e);
            }

            thread::sleep(Duration::from_secs(1));
        }
    });

    collector.join().unwrap();
}