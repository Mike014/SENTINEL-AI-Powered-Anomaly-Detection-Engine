import json
import time
import os

from pathlib import Path

LATEST_FILE = "sentinel_latest.json"
BUFFER_FILE = "sentinel_buffer.json"

def read_json(path):
    try:
        with open(path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        return data
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Impossibile caricare {path} | {type(e).__name__}: {e}")
        return None

def main():
    print("Sentinel Reader avviato.\n")

    while True:
        latest = read_json(LATEST_FILE)
        buffer = read_json(BUFFER_FILE)

        if latest:
            print(f"LATEST  | CPU: {latest['cpu_usage_pct']:.1f}% | RAM: {latest['ram_usage_pct']:.1f}%")

        if buffer:
            print(f"BUFFER  | {len(buffer)} snapshot | "
                  f"CPU media: {sum(s['cpu_usage_pct'] for s in buffer) / len(buffer):.1f}%")

        print("---")
        time.sleep(2)

if __name__ == "__main__":
    main()