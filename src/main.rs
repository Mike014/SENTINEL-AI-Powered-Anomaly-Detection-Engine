mod metrics;
mod socket_server;
mod storage;

use std::collections::VecDeque;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;
use sysinfo::System;

use crate::metrics::{collect_snapshot, MetricsSnapshot};
use crate::storage::{append_to_csv, write_atomic};

const BUFFER_CAPACITY: usize = 60;

fn main() {
    let mut sys = System::new_all();

    let buffer: Arc<Mutex<VecDeque<MetricsSnapshot>>> =
        Arc::new(Mutex::new(VecDeque::with_capacity(BUFFER_CAPACITY)));

    let buffer_writer = Arc::clone(&buffer);

    let (snapshot_tx, snapshot_rx) = mpsc::channel::<MetricsSnapshot>();

    let collector = thread::spawn(move || {
        println!("Sentinel Collector avviato. Campionamento ogni 1 secondo.");
        println!("Premi Ctrl+C per fermare.\n");

        loop {
            sys.refresh_cpu_usage();
            sys.refresh_memory();

            let snapshot = match collect_snapshot(&sys) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("[ERROR] collect_snapshot fallito: {}", e);
                    thread::sleep(Duration::from_secs(1));
                    continue;
                }
            };

            let _ = snapshot_tx.send(snapshot.clone());

            let buffer_snapshot: Vec<MetricsSnapshot> = {
                let mut buf = match buffer_writer.lock() {
                    Ok(b) => b,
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

            if let Err(e) = write_atomic(&snapshot, "sentinel_latest.tmp", "sentinel_latest.json") {
                eprintln!("[ERROR] scrittura sentinel_latest fallita: {}", e);
            }

            if let Err(e) = write_atomic(
                &buffer_snapshot,
                "sentinel_buffer.tmp",
                "sentinel_buffer.json",
            ) {
                eprintln!("[ERROR] scrittura sentinel_buffer fallita: {}", e);
            }

            if let Err(e) = append_to_csv(&snapshot, "sentinel_training.csv") {
                eprintln!("[ERROR] append CSV training fallito: {}", e);
            }

            thread::sleep(Duration::from_secs(1));
        }
    });

    if let Err(e) = socket_server::start_socket_server(snapshot_rx) {
        eprintln!("[ERROR] avvio socket server fallito: {}", e);
        eprintln!("[ERROR] il collector continua a funzionare senza socket.");
    }

    let _ = collector.join();
}
