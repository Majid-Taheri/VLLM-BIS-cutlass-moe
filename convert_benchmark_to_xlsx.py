#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert CUTLASS MoE benchmark summary files to an Excel spreadsheet.
Format matches KernelTuner benchmark style with horizontal layout.

Usage:
    pip install openpyxl
    python convert_benchmark_to_xlsx.py

Input:  benchmark_results/baseline_summary.txt
        benchmark_results/cutlass_summary.txt
Output: benchmark_results/cutlass_moe_comparison.xlsx
"""
import re
import os

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
except ImportError:
    print("Install openpyxl: pip install openpyxl")
    raise

RESULTS_DIR = "benchmark_results"
BASELINE_FILE = os.path.join(RESULTS_DIR, "baseline_summary.txt")
CUTLASS_FILE = os.path.join(RESULTS_DIR, "cutlass_summary.txt")
OUTPUT_FILE = os.path.join(RESULTS_DIR, "cutlass_moe_comparison.xlsx")


def parse_summary(filepath):
    """Parse summary file → {(test_name, concurrency): {metric: value}}."""
    results = {}
    current_test = None
    with open(filepath) as f:
        for line in f:
            line = line.strip() 
            m = re.match(r"---\s+(\S+)\s+\|\s+conc=(\d+)\s+---", line)
            if m:
                current_test = (m.group(1), int(m.group(2)))
                results[current_test] = {}
                continue
            m = re.match(r"(.+?):\s+([\d.]+)", line)
            if m and current_test:
                results[current_test][m.group(1).strip()] = float(m.group(2))
    return results


def main():
    if not os.path.exists(BASELINE_FILE) or not os.path.exists(CUTLASS_FILE):
        print(f"ERROR: Need both {BASELINE_FILE} and {CUTLASS_FILE}")
        return

    baseline = parse_summary(BASELINE_FILE)
    cutlass = parse_summary(CUTLASS_FILE)
    all_tests = sorted(set(baseline.keys()) | set(cutlass.keys()))

    # Group by test_name
    test_groups = {}
    for test_name, conc in all_tests:
        test_groups.setdefault(test_name, []).append(conc)
    for k in test_groups:
        test_groups[k].sort()

    wb = Workbook()
    ws = wb.active
    ws.title = "CUTLASS MoE vs Triton"

    # Styles
    header_fill = PatternFill(start_color="D9E2F3", end_color="D9E2F3", fill_type="solid")
    header2_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    green_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
    red_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
    bold = Font(bold=True)
    bold_white = Font(bold=True, color="FFFFFF")
    dark_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    center = Alignment(horizontal="center", vertical="center")
    thin = Border(
        left=Side("thin"), right=Side("thin"),
        top=Side("thin"), bottom=Side("thin"),
    )

    # Column layout:
    # A: Test | B: Config | C: Concurrency |
    # D-F: Baseline (OTPS, TTFT, TPOT) |
    # G-J: CUTLASS (OTPS, TTFT, TPOT, OTPS Increase %)

    # Row 1: Top header (merged)
    ws.merge_cells("A1:C1")
    ws.cell(1, 1, "").fill = dark_fill
    ws.merge_cells("D1:F1")
    c = ws.cell(1, 4, "Baseline (Triton)")
    c.fill = dark_fill; c.font = bold_white; c.alignment = center
    ws.merge_cells("G1:J1")
    c = ws.cell(1, 7, "CUTLASS SM90 Grouped GEMM")
    c.fill = dark_fill; c.font = bold_white; c.alignment = center

    # Row 2: Sub-headers
    sub_headers = [
        ("A", "Test"),
        ("B", "Config"),
        ("C", "Concurrency"),
        ("D", "OTPS"),
        ("E", "TTFT_P50 (ms)"),
        ("F", "TPOT (ms)"),
        ("G", "OTPS"),
        ("H", "TTFT_P50 (ms)"),
        ("I", "TPOT (ms)"),
        ("J", "OTPS Increase %"),
    ]
    for col_idx, (_, name) in enumerate(sub_headers, 1):
        c = ws.cell(2, col_idx, name)
        c.fill = header_fill
        c.font = bold
        c.alignment = center
        c.border = thin

    # Data rows
    row = 3
    for test_name, concurrencies in test_groups.items():
        # Parse test config from name
        # e.g. test1_batch8_seq1024 → "batch=8, seq=1024"
        parts = test_name.split("_")
        config_parts = []
        for p in parts[1:]:
            m = re.match(r"(batch|seq)(\d+)", p)
            if m:
                config_parts.append(f"{m.group(1)}={m.group(2)}")
        config_str = ", ".join(config_parts) if config_parts else test_name

        first_row = row
        for conc in concurrencies:
            bk = (test_name, conc)
            b = baseline.get(bk, {})
            c_data = cutlass.get(bk, {})

            b_otps = b.get("Output token throughput (tok/s)")
            b_ttft = b.get("Median TTFT (ms)")
            b_tpot = b.get("Mean TPOT (ms)")

            c_otps = c_data.get("Output token throughput (tok/s)")
            c_ttft = c_data.get("Median TTFT (ms)")
            c_tpot = c_data.get("Mean TPOT (ms)")

            # OTPS increase %
            if b_otps and c_otps and b_otps > 0:
                otps_increase = (c_otps - b_otps) / b_otps * 100
            else:
                otps_increase = None

            # Test name (only first row of group)
            if row == first_row:
                ws.cell(row, 1, test_name).font = bold
                ws.cell(row, 2, config_str)

            ws.cell(row, 3, conc).alignment = center

            # Baseline
            if b_otps is not None:
                ws.cell(row, 4, round(b_otps, 1))
            if b_ttft is not None:
                ws.cell(row, 5, round(b_ttft, 1))
            if b_tpot is not None:
                ws.cell(row, 6, round(b_tpot, 2))

            # CUTLASS
            if c_otps is not None:
                ws.cell(row, 7, round(c_otps, 1))
            if c_ttft is not None:
                ws.cell(row, 8, round(c_ttft, 1))
            if c_tpot is not None:
                ws.cell(row, 9, round(c_tpot, 2))

            # OTPS Increase %
            if otps_increase is not None:
                cell = ws.cell(row, 10, f"{otps_increase:+.2f}%")
                cell.alignment = center
                cell.font = bold
                if otps_increase > 1.0:
                    cell.fill = green_fill
                elif otps_increase < -1.0:
                    cell.fill = red_fill

            # Borders for all cells
            for col in range(1, 11):
                ws.cell(row, col).border = thin

            row += 1

        # Merge test name cells vertically
        if len(concurrencies) > 1:
            ws.merge_cells(start_row=first_row, start_column=1,
                           end_row=first_row + len(concurrencies) - 1, end_column=1)
            ws.cell(first_row, 1).alignment = Alignment(
                horizontal="center", vertical="center", wrap_text=True)
            ws.merge_cells(start_row=first_row, start_column=2,
                           end_row=first_row + len(concurrencies) - 1, end_column=2)
            ws.cell(first_row, 2).alignment = Alignment(
                horizontal="center", vertical="center", wrap_text=True)

    # Column widths
    col_widths = [28, 22, 14, 12, 16, 12, 12, 16, 12, 18]
    for i, w in enumerate(col_widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    ws.freeze_panes = "A3"

    wb.save(OUTPUT_FILE)
    print(f"✅ Saved: {OUTPUT_FILE}")
    print(f"   {row - 3} data rows, {len(test_groups)} test groups")


if __name__ == "__main__":
    main()