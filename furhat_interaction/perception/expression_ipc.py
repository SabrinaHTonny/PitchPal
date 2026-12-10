from __future__ import annotations

import json
import socket
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class ExpressionMessage:
    label: str
    confidence: float
    timestamp: float


class ExpressionIPCServer:
    """
    Localhost TCP server for receiving expression metadata.

    Only expression metadata is transmitted.
    No video, audio, or transcripts are stored.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
    ):
        self.host = host
        self.port = port
        self.server_socket: Optional[socket.socket] = None
        self.client_socket: Optional[socket.socket] = None

    def start(self) -> None:
        self.server_socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_STREAM,
        )

        self.server_socket.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_REUSEADDR,
            1,
        )

        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(1)

        print(
            f"[IPC] Listening on "
            f"{self.host}:{self.port}"
        )

    def accept(self) -> None:
        if self.server_socket is None:
            raise RuntimeError("IPC server has not been started.")

        self.client_socket, address = self.server_socket.accept()

        print(
            f"[IPC] Perception client connected from "
            f"{address}"
        )

    def receive(self) -> Optional[ExpressionMessage]:
        if self.client_socket is None:
            raise RuntimeError("No IPC client connected.")

        data = self.client_socket.recv(4096)

        if not data:
            return None

        for line in data.decode("utf-8").splitlines():
            if not line.strip():
                continue

            payload = json.loads(line)

            return ExpressionMessage(
                label=str(payload["label"]),
                confidence=float(payload["confidence"]),
                timestamp=float(payload["timestamp"]),
            )

        return None

    def close(self) -> None:
        if self.client_socket is not None:
            self.client_socket.close()
            self.client_socket = None

        if self.server_socket is not None:
            self.server_socket.close()
            self.server_socket = None

        print("[IPC] Closed.")


class ExpressionIPCClient:
    """
    Localhost TCP client for sending expression metadata.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
    ):
        self.host = host
        self.port = port
        self.socket: Optional[socket.socket] = None

    def connect(self) -> None:
        self.socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_STREAM,
        )

        self.socket.connect((self.host, self.port))

        print(
            f"[IPC] Connected to "
            f"{self.host}:{self.port}"
        )

    def send(
        self,
        label: str,
        confidence: float,
        timestamp: float,
    ) -> None:
        if self.socket is None:
            raise RuntimeError("IPC client is not connected.")

        message = ExpressionMessage(
            label=label,
            confidence=confidence,
            timestamp=timestamp,
        )

        payload = json.dumps(asdict(message))

        self.socket.sendall(
            (payload + "\n").encode("utf-8")
        )

    def close(self) -> None:
        if self.socket is not None:
            self.socket.close()
            self.socket = None

        print("[IPC] Closed.")