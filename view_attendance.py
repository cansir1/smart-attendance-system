"""
view_attendance.py  —  View and export attendance reports.

Usage
-----
  python view_attendance.py                  # today's report
  python view_attendance.py --date 2025-06-01
  python view_attendance.py --all            # all logs
  python view_attendance.py --export report.csv
"""

import csv
import argparse
import sys
from pathlib import Path
from datetime import date, datetime

LOG_DIR = Path("attendance_logs")


def _load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _print_table(rows: list[dict], title: str):
    if not rows:
        print(f"\n{title}\n  (no records)")
        return
    print(f"\n{'─'*55}")
    print(f"  {title}")
    print(f"{'─'*55}")
    print(f"  {'Name':<22} {'Date':<12} {'Time':<10} {'Conf%':<8}")
    print(f"  {'─'*20} {'─'*10} {'─'*8} {'─'*6}")
    for r in rows:
        conf = r.get("Confidence%", "—")
        print(f"  {r['Name']:<22} {r['Date']:<12} {r['Time']:<10} {conf:<8}")
    print(f"{'─'*55}")
    print(f"  Total: {len(rows)} record(s)")


def report_today():
    path = LOG_DIR / f"attendance_{date.today().isoformat()}.csv"
    rows = _load_csv(path)
    _print_table(rows, f"Attendance — {date.today().isoformat()} (today)")


def report_date(d: str):
    path = LOG_DIR / f"attendance_{d}.csv"
    rows = _load_csv(path)
    _print_table(rows, f"Attendance — {d}")


def report_all():
    if not LOG_DIR.exists():
        print("No logs found.")
        return
    files = sorted(LOG_DIR.glob("attendance_*.csv"))
    if not files:
        print("No log files found.")
        return
    all_rows = []
    for f in files:
        all_rows.extend(_load_csv(f))
    _print_table(all_rows, f"All Attendance Records  ({len(files)} days)")


def export(output: str):
    if not LOG_DIR.exists():
        print("No logs found.")
        return
    files = sorted(LOG_DIR.glob("attendance_*.csv"))
    rows = []
    for f in files:
        rows.extend(_load_csv(f))
    if not rows:
        print("Nothing to export.")
        return
    with open(output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Name", "Date", "Time", "Confidence%"])
        w.writeheader()
        w.writerows(rows)
    print(f"Exported {len(rows)} records → {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View attendance reports")
    parser.add_argument("--date", "-d", help="Specific date (YYYY-MM-DD)")
    parser.add_argument("--all", "-a", action="store_true", help="Show all records")
    parser.add_argument("--export", "-e", metavar="FILE", help="Export to CSV file")
    args = parser.parse_args()

    if args.export:
        export(args.export)
    elif args.all:
        report_all()
    elif args.date:
        report_date(args.date)
    else:
        report_today()
