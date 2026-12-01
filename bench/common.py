"""Framework-independent benchmark helpers (memory footprint sampling, machine capture)."""
import ctypes
import os
import platform
import statistics
import subprocess
import threading
import time


# ----------------------------------------------------------------------------- memory sampling
class _RUsage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]


_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


def phys_footprint():
    """Physical footprint (bytes) of this process, as Activity Monitor's 'Memory' column."""
    ru = _RUsage()
    # RUSAGE_INFO_V2 = 2; field order: user_time, system_time, pkg_idle_wkups, interrupt_wkups,
    # pageins, wired_size, resident_size, phys_footprint, ...
    _libproc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(ru))
    return ru.f7


class FootprintSampler:
    def __init__(self, period=0.05):
        self.period, self.peak, self._stop = period, 0, threading.Event()

    def __enter__(self):
        self.peak = phys_footprint()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, phys_footprint())
            time.sleep(self.period)

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, phys_footprint())


# ----------------------------------------------------------------------------- machine capture
def _mlx_version():
    try:
        import mlx.core as mx
        return mx.__version__
    except ImportError:
        return None


def machine():
    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as e:  # noqa
            return f"ERR {e}"
    hw = sh("system_profiler SPHardwareDataType | grep -E 'Model Name|Chip|Total Number of Cores|Memory'")
    gpu = sh("system_profiler SPDisplaysDataType | grep -E 'Total Number of Cores'")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return {
        "hardware": hw, "gpu": gpu, "macos": platform.mac_ver()[0],
        "power": sh("pmset -g batt | head -1"), "lowpower": sh("pmset -g | grep -i lowpowermode"),
        "thermal": sh("pmset -g therm | tail -n +2"),
        "mlx": _mlx_version(),
        "git": sh(f"git -C {root} rev-parse --short HEAD") + (" (dirty)" if sh(f"git -C {root} status --porcelain") else ""),
    }


def summarize(xs):
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]
    return {"median": statistics.median(xs), "p10": q(0.1), "p90": q(0.9), "n": len(xs)}


