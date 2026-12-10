from perception.expression_ipc import ExpressionIPCServer


def main():
    server = ExpressionIPCServer(
        host="127.0.0.1",
        port=8765,
    )

    try:
        server.start()
        server.accept()

        print()
        print("Waiting for expression messages...")
        print("Press Ctrl+C to stop.")
        print()

        while True:
            message = server.receive()

            if message is None:
                print("IPC client disconnected.")
                break

            print(
                f"[RECEIVED] "
                f"label={message.label} "
                f"confidence={message.confidence:.3f} "
                f"timestamp={message.timestamp:.3f}",
                flush=True,
            )

    except KeyboardInterrupt:
        print()
        print("Receiver stopped.")

    finally:
        server.close()


if __name__ == "__main__":
    main()
