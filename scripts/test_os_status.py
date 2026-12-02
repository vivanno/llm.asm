"""Boot Phase 2 under QEMU TCG and exercise /status with the upstream test model."""
import argparse
import socket
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from os_status import query, read_prompt
from test_model_check import make_asmbin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qemu", default="qemu-system-x86_64")
    parser.add_argument("--kernel", default="build/asm-llm-os.elf")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as listener:
        model = Path(tmp) / "fixture.asmbin"
        model.write_bytes(make_asmbin(2))
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(20)
        port = listener.getsockname()[1]
        cmd = [args.qemu, "-accel", "tcg", "-cpu", "max", "-smp", "1", "-m", "256M",
               "-kernel", args.kernel, "-initrd", str(model), "-append", "ctx=64 max_tokens=1",
               "-display", "none", "-monitor", "none", "-nic", "none", "-no-reboot",
               "-serial", f"tcp:127.0.0.1:{port}"]
        with subprocess.Popen(cmd) as vm:
            try:
                sock, _ = listener.accept()
                with sock:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    read_prompt(sock, time.monotonic() + 30)
                    initial = query(sock, 5)
                    assert initial["cores"] == 1 and initial["context_capacity"] == 64
                    assert initial["context_used"] == 0
                    print("PASS boot readiness and actual configured limits", initial)
                    sock.sendall(b"Hi\n")
                    reply = read_prompt(sock, time.monotonic() + 30)
                    assert b"[asm-llm-os] decode" in reply, reply
                    populated = query(sock, 5)
                    assert populated["context_used"] > 0, populated
                    samples = []
                    for _ in range(100):
                        start = time.perf_counter_ns()
                        assert query(sock, 5) == populated
                        samples.append((time.perf_counter_ns() - start) / 1e6)
                    print("PASS generated one turn and preserved its context across 100 probes", populated)
                    sock.sendall(b"/clear\n")
                    read_prompt(sock, time.monotonic() + 5)
                    assert query(sock, 5) == initial
                    print("PASS /clear restored the original status")
                    print(f"100 serial round trips: median {statistics.median(samples):.3f} ms, "
                          f"p95 {sorted(samples)[94]:.3f} ms (nearest rank)")
            finally:
                vm.terminate()
                vm.wait(timeout=10)


if __name__ == "__main__":
    main()
