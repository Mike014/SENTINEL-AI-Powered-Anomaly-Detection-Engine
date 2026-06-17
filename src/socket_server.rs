// Server TCP loopback su 127.0.0.1:7878.
// Scelta TCP invece di Unix Domain Socket perché il progetto
// deve girare su Windows nativo, dove UDS non è disponibile.
// Loopback locale ha latenza irrilevante per sampling a 1 Hz.

use std::io::{Write, ErrorKind};
use std::net::{TcpListener, Shutdown};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use crate::metrics::MetricsSnapshot;

const BIND_ADDR: &str = "127.0.0.1:7878";

pub fn start_socket_server(
    rx: mpsc::Receiver<MetricsSnapshot>,
) -> Result<thread::JoinHandle<()>, String> {
    let listener = match TcpListener::bind(BIND_ADDR) {
        Ok(l) => l,
        Err(e) => {
            return Err(format!(
                "[socket_server] bind su {} fallito: {}",
                BIND_ADDR, e
            ));
        }
    };

    println!(
        "[socket_server] in ascolto su {} (TCP loopback, blocking I/O)",
        BIND_ADDR
    );

    let clients: Arc<Mutex<Vec<mpsc::Sender<String>>>> =
        Arc::new(Mutex::new(Vec::new()));

    let acceptor_clients = Arc::clone(&clients);
    thread::spawn(move || {
        for stream in listener.incoming() {
            match stream {
                Ok(s) => {
                    if let Ok(peer) = s.peer_addr() {
                        println!("[socket_server] nuovo client connesso: {}", peer);
                    }

                    let mut writer_stream = match s.try_clone() {
                        Ok(c) => c,
                        Err(e) => {
                            eprintln!("[socket_server] try_clone fallito: {}", e);
                            continue;
                        }
                    };

                    let (client_tx, client_rx) = mpsc::channel::<String>();

                    thread::spawn(move || {
                        for line in &client_rx {
                            if let Err(e) = writer_stream.write_all(line.as_bytes()) {
                                if e.kind() == ErrorKind::BrokenPipe {
                                    println!("[socket_server] client disconnesso (broken pipe)");
                                } else if e.kind() == ErrorKind::ConnectionReset {
                                    println!("[socket_server] client disconnesso (connection reset)");
                                } else {
                                    eprintln!("[socket_server] write error sul client thread: {}", e);
                                }
                                let _ = writer_stream.shutdown(Shutdown::Both);
                                break;
                            }
                        }
                    });

                    match acceptor_clients.lock() {
                        Ok(mut guard) => {
                            guard.push(client_tx);
                        }
                        Err(e) => {
                            eprintln!("[socket_server] lock clients fallito: {}", e);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[socket_server] accept error: {}", e);
                }
            }
        }
    });

    let broadcaster = thread::spawn(move || {
        for snapshot in rx {
            let json = match serde_json::to_string(&snapshot) {
                Ok(j) => j,
                Err(e) => {
                    eprintln!("[socket_server] serializzazione snapshot fallita: {}", e);
                    continue;
                }
            };
            let line = format!("{}\n", json);

            match clients.lock() {
                Ok(mut guard) => {
                    guard.retain(|tx| tx.send(line.clone()).is_ok());
                }
                Err(e) => {
                    eprintln!("[socket_server] lock clients fallito: {}", e);
                }
            }
        }

        println!("[socket_server] channel chiuso — server terminato");
    });

    Ok(broadcaster)
}
