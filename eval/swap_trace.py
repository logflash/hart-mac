import argparse
import csv
import ctypes
import json
import os
import resource
import sys
import threading
import time
from pathlib import Path

import eval.quality_benchmark as benchmark

GB = 1e9
PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")
HOST_VM_INFO64 = 4
RUSAGE_INFO_V2 = 2
DEFAULT_PROMPTS = "eval/hart_paper_prompts_16.json"

libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
libc.mach_host_self.restype = ctypes.c_uint32
host_port = libc.mach_host_self()


class ProcessUsage(ctypes.Structure):
    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        ("user_time", ctypes.c_uint64),
        ("system_time", ctypes.c_uint64),
        ("pkg_idle_wkups", ctypes.c_uint64),
        ("interrupt_wkups", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("wired_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
        ("padding", ctypes.c_uint64 * 32),
    ]


class VMStatistics(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


class SwapUsage(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64),
        ("available", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
        ("page_size", ctypes.c_uint32),
        ("encrypted", ctypes.c_uint32),
    ]


def read_sysctl(name, value):
    size = ctypes.c_size_t(ctypes.sizeof(value))
    status = libc.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0)
    if status != 0:
        raise OSError("sysctlbyname failed for " + name.decode())
    return value


def read_process_usage():
    usage = ProcessUsage()
    status = libproc.proc_pid_rusage(os.getpid(), RUSAGE_INFO_V2, ctypes.byref(usage))
    if status != 0:
        raise OSError("proc_pid_rusage failed")
    return usage


def read_vm_statistics():
    statistics = VMStatistics()
    integer_bytes = ctypes.sizeof(ctypes.c_int32)
    count = ctypes.c_uint32(ctypes.sizeof(statistics) // integer_bytes)
    status = libc.host_statistics64(
        host_port, HOST_VM_INFO64, ctypes.byref(statistics), ctypes.byref(count)
    )
    if status != 0:
        raise OSError("host_statistics64 failed")
    return statistics


def take_snapshot(start_time):
    usage = read_process_usage()
    statistics = read_vm_statistics()
    swap = read_sysctl(b"vm.swapusage", SwapUsage())
    pressure = read_sysctl(b"kern.memorystatus_vm_pressure_level", ctypes.c_int32())
    cpu = resource.getrusage(resource.RUSAGE_SELF)
    row = {}
    row["t"] = round(time.perf_counter() - start_time, 4)
    row["proc_footprint_gb"] = round(usage.phys_footprint / GB, 4)
    row["proc_cpu_user_s"] = round(cpu.ru_utime, 4)
    row["proc_cpu_system_s"] = round(cpu.ru_stime, 4)
    row["sys_swap_used_gb"] = round(swap.used / GB, 4)
    row["sys_swap_total_gb"] = round(swap.total / GB, 4)
    row["sys_pressure_level"] = pressure.value
    row["sys_free_pages"] = statistics.free_count
    row["sys_wired_pages"] = statistics.wire_count
    row["sys_compressor_pages"] = statistics.compressor_page_count
    row["sys_swapin_pages"] = statistics.swapins
    row["sys_swapout_pages"] = statistics.swapouts
    row["sys_compression_pages"] = statistics.compressions
    row["sys_decompression_pages"] = statistics.decompressions
    return row


class Tracer:
    def __init__(self, sample_period):
        self.start_time = time.perf_counter()
        self.sample_period = sample_period
        self.samples = []
        self.events = []
        self.image_index = -1
        self.image_kind = "load"
        self.sync = None
        self.torch = None
        self.mx = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.sample_loop, daemon=True)
        self.thread.start()

    def sample_loop(self):
        while not self.stop_event.wait(self.sample_period):
            self.samples.append(take_snapshot(self.start_time))

    def mark(self, label):
        if self.sync is not None:
            self.sync()
        row = take_snapshot(self.start_time)
        row["label"] = label
        row["image"] = self.image_index
        row["kind"] = self.image_kind
        if self.torch is not None:
            tensor_bytes = self.torch.mps.current_allocated_memory()
            driver_bytes = self.torch.mps.driver_allocated_memory()
            row["mps_tensor_gb"] = round(tensor_bytes / GB, 4)
            row["mps_driver_gb"] = round(driver_bytes / GB, 4)
        if self.mx is not None:
            row["mlx_active_gb"] = round(self.mx.get_active_memory() / GB, 4)
            row["mlx_cache_gb"] = round(self.mx.get_cache_memory() / GB, 4)
        self.events.append(row)

    def close(self):
        self.stop_event.set()
        self.thread.join()


class TorchStageMarker:
    def __init__(self, backend, tracer):
        import hart.utils as hart_utils

        self.tracer = tracer
        self.scale_index = 0
        model = backend.model
        self.grid_sizes = list(model.patch_nums)

        self.original_encode_prompts = hart_utils.encode_prompts
        hart_utils.encode_prompts = self.encode_prompts

        model.blocks[0].register_forward_pre_hook(self.before_first_block)

        self.original_sample = model.diffloss.sample
        model.diffloss.sample = self.sample

        vae = model.vae_proxy[0]
        self.original_decode = vae.fhat_to_img
        vae.fhat_to_img = self.decode

    def encode_prompts(self, *args, **kwargs):
        self.scale_index = 0
        self.tracer.mark("text")
        return self.original_encode_prompts(*args, **kwargs)

    def before_first_block(self, module, inputs):
        index = self.scale_index
        if index >= len(self.grid_sizes):
            index = len(self.grid_sizes) - 1
        self.tracer.mark("ar_" + str(self.grid_sizes[index]))
        self.scale_index = self.scale_index + 1

    def sample(self, *args, **kwargs):
        self.tracer.mark("diffusion")
        return self.original_sample(*args, **kwargs)

    def decode(self, *args, **kwargs):
        self.tracer.mark("decode")
        return self.original_decode(*args, **kwargs)


def write_csv(path, rows):
    if len(rows) == 0:
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path, args, note, latencies, tracer):
    footprints = []
    for row in tracer.samples:
        footprints.append(row["proc_footprint_gb"])
    for row in tracer.events:
        footprints.append(row["proc_footprint_gb"])
    if len(latencies) > 0:
        mean_latency = sum(latencies) / len(latencies)
    else:
        mean_latency = None
    if len(footprints) > 0:
        footprint_peak = max(footprints)
    else:
        footprint_peak = None
    summary = {
        "backend": args.backend,
        "fastvar": args.fastvar,
        "quant_bits": args.quant_bits,
        "cfg_cutoff": args.cfg_cutoff,
        "cfg_mode": args.cfg_mode,
        "diffusion_steps": args.diffusion_steps,
        "mps_trim_memory": args.mps_trim_memory,
        "mps_fp16_text": args.mps_fp16_text,
        "mlx_cache_limit_gb": args.mlx_cache_limit_gb,
        "n": args.n,
        "warmup": args.warmup,
        "note": note,
        "page_bytes": PAGE_BYTES,
        "completed_images": len(latencies),
        "latencies_s": latencies,
        "mean_latency_s": mean_latency,
        "sampled_footprint_peak_gb": footprint_peak,
    }
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def parse_trace_arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--out", required=True, help="Folder for the trace files.")
    parser.add_argument("--sample-period", type=float, default=1.0)
    parser.add_argument("--note", default="", help="Free text stored in the summary.")
    options, benchmark_arguments = parser.parse_known_args()
    if options.sample_period <= 0:
        parser.error("--sample-period must be positive")
    default_arguments = ["--n", "3", "--warmup", "1", "--prompts", DEFAULT_PROMPTS]
    forced_arguments = ["--mode", "generate", "--output-dir", options.out]
    sys.argv = (
        [sys.argv[0]] + default_arguments + benchmark_arguments + forced_arguments
    )
    args = benchmark.parse_args()
    return options, args


def main():
    if PAGE_BYTES != 16384:
        raise RuntimeError("Expected 16 KB pages; run with a native arm64 Python.")
    options, args = parse_trace_arguments()
    if args.backend not in ("mps", "mlx"):
        raise RuntimeError("swap_trace supports --backend mps and --backend mlx")
    out = Path(options.out)
    images_dir = out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    records = benchmark.load_prompt_file(Path(args.prompts), args.n)

    tracer = Tracer(options.sample_period)
    latencies = []
    try:
        tracer.mark("load_start")
        backend = benchmark.make_backend(args)
        if args.backend == "mps":
            tracer.sync = backend.sync
            tracer.torch = backend.torch
            TorchStageMarker(backend, tracer)
        else:
            tracer.mx = backend.mx
        tracer.mark("load_end")

        total_images = args.warmup + args.n
        for index in range(total_images):
            is_warmup = index < args.warmup
            if is_warmup:
                record = records[index % len(records)]
                seed = 1_000_000 + index
                tracer.image_kind = "warmup"
            else:
                record = records[index - args.warmup]
                seed = record["seed"]
                tracer.image_kind = "measured"
            tracer.image_index = index
            tracer.mark("image_start")
            begin = time.perf_counter()
            image = backend.generate(record["prompt"], seed)
            seconds = time.perf_counter() - begin
            tracer.mark("image_end")
            if not is_warmup:
                latencies.append(seconds)
                benchmark.save_image(image, images_dir / record["file"])
            print(
                f"{args.backend} {tracer.image_kind} image {index}: {seconds:.2f} s",
                flush=True,
            )
    finally:
        tracer.close()
        write_csv(out / "events.csv", tracer.events)
        write_csv(out / "samples.csv", tracer.samples)
        write_summary(out / "trace_summary.json", args, options.note, latencies, tracer)


if __name__ == "__main__":
    main()
