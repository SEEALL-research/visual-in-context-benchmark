import csv, time
from pathlib import Path

class SimpleLogger:
    def __init__(self, out_dir: str, name: str = "metrics.csv", fieldnames: list = None, continued_run: bool = False):
        self.path = Path(out_dir) / name
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.query_ids_already_processed = set()
        self.continued_run = continued_run

        if self.continued_run and self.path.exists():
            self.f = open(self.path, "a", newline="", encoding="utf-8")
            with open(self.path, "r", newline="", encoding="utf-8") as f_read:
                reader = csv.DictReader(f_read)
                for row in reader:
                    if "id" in row:
                        self.query_ids_already_processed.add(int(row["id"]))
        else:
            self.f = open(self.path, "w", newline="", encoding="utf-8")
        self.w = None

        # If fieldnames provided, write header immediately so the file is never empty
        if fieldnames and len(self.query_ids_already_processed) == 0:
            self.w = csv.DictWriter(self.f, fieldnames=fieldnames, extrasaction="ignore")
            self.w.writeheader()
            self.f.flush()
    def log(self, row: dict):
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(row.keys()))
            if len(self.query_ids_already_processed) == 0:
                self.w.writeheader()
        self.w.writerow(row); self.f.flush()
    def close(self): 
        try: self.f.close()
        except: pass
