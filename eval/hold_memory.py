import argparse
import ctypes
import math
import mmap
import os
import sys
import time

GB = 1e9
CHUNK_BYTES = 64 * 1024 * 1024


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gigabytes", type=float)
    args = parser.parse_args()
    if not math.isfinite(args.gigabytes) or args.gigabytes <= 0:
        parser.error("gigabytes must be a positive number")
    size = int(args.gigabytes * GB)

    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    region = mmap.mmap(-1, size)
    address = ctypes.addressof(ctypes.c_char.from_buffer(region))
    status = libc.mlock(ctypes.c_void_p(address), ctypes.c_size_t(size))
    if status != 0:
        print("mlock failed with errno", ctypes.get_errno(), flush=True)
        sys.exit(1)

    offset = 0
    while offset < size:
        length = min(CHUNK_BYTES, size - offset)
        region[offset : offset + length] = os.urandom(length)
        offset = offset + length
    print(f"HELD {args.gigabytes:.2f} GB", flush=True)

    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
