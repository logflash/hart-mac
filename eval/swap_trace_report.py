import csv
import json
import sys
from pathlib import Path

USAGE = "usage: python -m eval.swap_trace_report <trace folder>"

GB = 1e9
SMALL_SCALES = [
    "ar_2",
    "ar_3",
    "ar_4",
    "ar_5",
    "ar_7",
    "ar_9",
    "ar_12",
    "ar_16",
    "ar_21",
    "ar_27",
]
STAGE_ORDER = [
    "setup",
    "text",
    "ar_1",
    "ar_2_to_27",
    "ar_36",
    "ar_48",
    "ar_64",
    "diffusion",
    "decode",
    "image",
]
PAGE_COUNTERS = [
    ("sys_swapin_pages", "sys_swapin_gb"),
    ("sys_swapout_pages", "sys_swapout_gb"),
    ("sys_compression_pages", "sys_compressed_gb"),
    ("sys_decompression_pages", "sys_decompressed_gb"),
]
MEMORY_COLUMNS = [
    "proc_footprint_gb",
    "mps_tensor_gb",
    "mps_driver_gb",
    "mlx_active_gb",
    "mlx_cache_gb",
]
TABLE_COLUMNS = [
    "seconds",
    "sys_swapin_gb",
    "sys_swapout_gb",
    "sys_compressed_gb",
    "sys_decompressed_gb",
    "proc_cpu_s",
]


def read_events(path):
    rows = []
    with open(path, newline="") as handle:
        for raw in csv.DictReader(handle):
            row = {}
            for key, value in raw.items():
                if value is None or value == "":
                    continue
                if key in ("label", "kind"):
                    row[key] = value
                else:
                    row[key] = float(value)
            rows.append(row)
    return rows


def stage_name(label, has_stages):
    if label in SMALL_SCALES:
        return "ar_2_to_27"
    if label == "image_start":
        if has_stages:
            return "setup"
        return "image"
    return label


def interval(first, second, page_bytes):
    result = {}
    result["seconds"] = second["t"] - first["t"]
    for source, target in PAGE_COUNTERS:
        pages = second[source] - first[source]
        result[target] = pages * page_bytes / GB
    cpu_first = first["proc_cpu_user_s"] + first["proc_cpu_system_s"]
    cpu_second = second["proc_cpu_user_s"] + second["proc_cpu_system_s"]
    result["proc_cpu_s"] = cpu_second - cpu_first
    return result


def add_into(total, part):
    for key, value in part.items():
        total[key] = total.get(key, 0.0) + value


def format_row(name, values):
    line = name.ljust(12)
    for column in TABLE_COLUMNS:
        line = line + str(values[column]).rjust(21)
    return line


def main():
    if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help"):
        print(USAGE)
        sys.exit(0)
    if len(sys.argv) != 2:
        print(USAGE)
        sys.exit(1)
    folder = Path(sys.argv[1])
    summary_path = folder / "trace_summary.json"
    if not summary_path.exists():
        print("No trace_summary.json in", folder)
        sys.exit(1)
    summary = json.loads(summary_path.read_text())
    page_bytes = summary["page_bytes"]
    events = read_events(folder / "events.csv")

    images = {}
    for event in events:
        if event["kind"] != "measured":
            continue
        index = int(event["image"])
        if index not in images:
            images[index] = []
        images[index].append(event)

    complete_images = {}
    for index in images:
        if images[index][-1]["label"] == "image_end":
            complete_images[index] = images[index]
    image_count = len(complete_images)
    if image_count == 0:
        print("The trace has no complete measured image.")
        sys.exit(1)

    stage_totals = {}
    memory_totals = {}
    per_image = []
    for index in sorted(complete_images):
        rows = complete_images[index]
        whole = interval(rows[0], rows[-1], page_bytes)
        whole["image"] = index
        per_image.append(whole)
        has_stages = len(rows) > 2
        seen_in_this_image = []
        for position in range(len(rows) - 1):
            current = rows[position]
            following = rows[position + 1]
            name = stage_name(current["label"], has_stages)
            if name not in stage_totals:
                stage_totals[name] = {}
                memory_totals[name] = {}
            add_into(stage_totals[name], interval(current, following, page_bytes))
            if name not in seen_in_this_image:
                seen_in_this_image.append(name)
                for column in MEMORY_COLUMNS:
                    if column in current:
                        previous = memory_totals[name].get(column, 0.0)
                        memory_totals[name][column] = previous + current[column]

    ordered_names = []
    for name in STAGE_ORDER:
        if name in stage_totals:
            ordered_names.append(name)
    for name in stage_totals:
        if name not in ordered_names:
            ordered_names.append(name)

    stages = []
    for name in ordered_names:
        row = {"stage": name}
        for key, value in stage_totals[name].items():
            row[key] = round(value / image_count, 3)
        for column, value in memory_totals[name].items():
            row[column + "_at_start"] = round(value / image_count, 3)
        stages.append(row)

    mean_image = {}
    for item in per_image:
        for key, value in item.items():
            if key != "image":
                mean_image[key] = mean_image.get(key, 0.0) + value / image_count
    for key in mean_image:
        mean_image[key] = round(mean_image[key], 3)

    report = {
        "summary": summary,
        "mean_per_image": mean_image,
        "stages": stages,
        "per_image": per_image,
    }
    report_path = folder / "trace_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    header = "stage".ljust(12)
    for column in TABLE_COLUMNS:
        header = header + column.rjust(21)
    print(header)
    for row in stages:
        print(format_row(row["stage"], row))
    print(format_row("per image", mean_image))
    latencies = summary["latencies_s"]
    print("mean latency (s):", round(sum(latencies) / len(latencies), 2))
    print("sampled footprint peak (GB):", summary["sampled_footprint_peak_gb"])


if __name__ == "__main__":
    main()
