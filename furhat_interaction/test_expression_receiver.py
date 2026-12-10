from perception.expression_ipc import ExpressionIPCServer


server = ExpressionIPCServer()

try:
    server.start()
    server.accept()

    while True:
        message = server.receive()

        if message is None:
            break

        print(
            f"[RECEIVED] "
            f"label={message.label} "
            f"confidence={message.confidence:.3f} "
            f"timestamp={message.timestamp:.3f}"
        )

except KeyboardInterrupt:
    print("\nReceiver stopped.")

finally:
    server.close()
