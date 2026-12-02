"""Host probe regression tests (Python standard library)."""
import socket
import threading
import unittest
from os_status import query


class StatusProbeTests(unittest.TestCase):
    def exchange(self, chunks):
        client, guest = socket.socketpair()
        with client:
            def reply():
                with guest:
                    request = guest.makefile("rb")
                    with request:
                        if request.readline() == b"/status\n":
                            for chunk in chunks:
                                guest.sendall(chunk)
            thread = threading.Thread(target=reply)
            thread.start()
            try:
                return query(client, 2)
            finally:
                thread.join(3)

    def test_fragmented_record(self):
        record = b'LLM_STATUS {"version":1,"ready":true,"cores":2,"context_used":17,"context_capacity":64}'
        self.assertEqual(self.exchange([b"/status\r\n", record[:12], record[12:], b"\r\nasm-", b"llm> "])["context_used"], 17)

    def test_invalid_responses(self):
        good = b'LLM_STATUS {"version":1,"ready":true,"cores":2,"context_used":0,"context_capacity":64}'
        for data in [b"unknown command", good + b"\n" + good, good.replace(b'"version":1', b'"version":2'),
                     good.replace(b'"cores":2', b'"cores":false'), good.replace(b'"context_used":0', b'"context_used":65'),
                     b"LLM_STATUS {"]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.exchange([data, b"\nasm-llm> "])

    def test_disconnect(self):
        with self.assertRaises(ConnectionError):
            self.exchange([b"partial"])

    def test_timeout(self):
        client, guest = socket.socketpair()
        with client, guest, self.assertRaises(TimeoutError):
            query(client, 0.05)


if __name__ == "__main__":
    unittest.main()
