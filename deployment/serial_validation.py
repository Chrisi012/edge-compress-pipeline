"""Collect an ordered validation pass and subsequent live windows over UART."""

import argparse
import time
from pathlib import Path

import numpy as np

if __package__:
    from .evidence import codes
    from .inference import verify
else:
    from evidence import codes
    from inference import verify


def capture(port, log, samples, quant, windows):
    def wait(marker):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            line = port.readline()
            if line:
                log.write(line)
                if marker in line:
                    return
        raise TimeoutError(f"Missing firmware marker {marker!r}")

    wait(b"EDGE_VALIDATE ready")
    for x in samples:
        data = codes(x, quant)
        port.write(b"V")
        for i in range(0, len(data), 32):
            wait(b"EDGE_NEXT")
            port.write(data[i : i + 32].hex().encode())
        wait(b"EDGE_PRED ")
    port.write(b"X")
    wait(b"EDGE_BENCH ")
    for _ in range(windows):
        wait(b"EDGE_MEMORY phase=stream ")


def main():
    import serial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("log", type=Path)
    parser.add_argument("--windows", type=int, default=100)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    meta = verify(root)
    if not meta["measurement_only"] or args.windows < 10:
        parser.error("Use --for-measurement and at least ten live windows")
    samples = np.load(root / "samples.npy", allow_pickle=False)
    with serial.Serial(args.port, 115200, timeout=1) as port, args.log.open("xb") as log:
        print("Reset the board now.")
        capture(port, log, samples, meta["quantization"], args.windows)


if __name__ == "__main__":
    main()
