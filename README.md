# System Sentinel

## Overview

**System Sentinel** is a lightweight, reliable system metrics collector written in Rust.

In **Phase 0**, the project focuses on collecting real-time CPU and RAM usage data from the operating system, storing it efficiently in memory, and exposing it to Python via atomic JSON files.

This foundation will feed both training data for an LSTM model (Phase 1) and real-time inference (Phase 3).

---

## What It Does

- Collects CPU and RAM metrics **every second** using the `sysinfo` crate.
- Maintains a **thread-safe circular buffer** holding the last 60 seconds of data.
- Writes data atomically to disk to ensure zero corruption for Python consumers.
- Produces two clean JSON files:
  - `sentinel_latest.json` — Latest single snapshot (for real-time use)
  - `sentinel_buffer.json` — Last 60 snapshots (for model training)

---

## Key Features

- **High performance & low overhead** (Rust)
- **Thread-safe** circular buffer using `Arc<Mutex<VecDeque<...>>>`
- **Atomic writes** (write to `.tmp` → `rename`) — safe for concurrent reading
- Robust error handling (no panics in production)
- Clean, serializable data structures with `serde`
- Ready for integration with Python-based ML pipeline

---

## Project Status

**Phase 0 — Foundation & Data Collector** 
This is the initial phase of a larger project. The README and documentation will be continuously updated as new phases are completed.

**Upcoming phases:**
- Phase 1: LSTM Model Training
- Phase 2: Model Optimization & Evaluation
- Phase 3: Real-time Inference & Alerting

---

**Status**: In active development — Phase 0 complete.


