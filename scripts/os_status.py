"""Read one Phase 2 /status response through a dedicated QEMU COM1 socket."""
import argparse
import json
import socket
import sys
import time

PROMPT = b"asm-llm> "
PREFIX = b"LLM_STATUS "


def read_prompt(sock, deadline):
    """Allow split TCP frames. Bound both elapsed time and received bytes."""
    buf = bytearray()
    while not buf.endswith(PROMPT):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("guest did not return to the console prompt")
        sock.settimeout(remaining)
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("guest serial connection closed before prompt")
        buf.extend(chunk)
        if len(buf) > 65536:
            raise ValueError("console response exceeds 64 KiB")
    return bytes(buf)


def query(sock, timeout):
    deadline = time.monotonic() + timeout
    sock.settimeout(timeout)
    sock.sendall(b"/status\n")
    lines = read_prompt(sock, deadline).splitlines()
    records = [line[len(PREFIX):] for line in lines if line.startswith(PREFIX)]
    if len(records) != 1:
        raise ValueError("expected one LLM_STATUS record from the guest")
    record = json.loads(records[0])
    if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] != 1:
        raise ValueError("unsupported status record")
    if record.get("ready") is not True:
        raise ValueError("guest did not report ready")
    fields = ("cores", "context_used", "context_capacity")
    if any(type(record.get(k)) is not int for k in fields):
        raise ValueError("invalid status counters")
    if record["cores"] < 1 or not 0 <= record["context_used"] <= record["context_capacity"] or record["context_capacity"] < 1:
        raise ValueError("status counters out of range")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4444)
    parser.add_argument("--timeout", type=int, default=10, help="seconds per operation")
    parser.add_argument("--wait-boot", action="store_true", help="wait for the first prompt of a freshly started VM")
    args = parser.parse_args()
    if args.timeout <= 0 or not 1 <= args.port <= 65535:
        parser.error("expected a positive timeout and port 1..65535")
    try:
        with socket.create_connection(("127.0.0.1", args.port), args.timeout) as sock:
            if args.wait_boot:
                read_prompt(sock, time.monotonic() + args.timeout)
            print(json.dumps(query(sock, args.timeout)))
    except (OSError, ValueError) as exc:
        print(f"status probe failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
