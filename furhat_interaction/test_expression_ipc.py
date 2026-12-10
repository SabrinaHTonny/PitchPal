import time
import threading

from perception.expression_ipc import (
    ExpressionIPCClient,
    ExpressionIPCServer,
)


def server_test():
    server = ExpressionIPCServer()

    try:
        server.start()
        server.accept()

        message = server.receive()

        print()
        print("Received expression:")
        print(message)

    finally:
        server.close()


def client_test():
    time.sleep(0.5)

    client = ExpressionIPCClient()

    try:
        client.connect()

        client.send(
            label="happy",
            confidence=0.95,
            timestamp=time.time(),
        )

    finally:
        client.close()


if __name__ == "__main__":
    server_thread = threading.Thread(
        target=server_test
    )

    client_thread = threading.Thread(
        target=client_test
    )

    server_thread.start()
    client_thread.start()

    server_thread.join()
    client_thread.join()

    print()
    print("=" * 50)
    print("IPC TEST COMPLETE")
    print("=" * 50)