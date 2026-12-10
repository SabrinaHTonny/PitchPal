from furhat.client import FurhatInterface


def main():
    furhat = FurhatInterface()

    try:
        furhat.connect()

        print("Furhat connection test successful.")

        furhat.attend_user()

        furhat.say(
            "Hello. I am connected and ready for PitchPal."
        )

    except Exception as exc:
        print(f"[Furhat ERROR] {exc}")

    finally:
        furhat.disconnect()


if __name__ == "__main__":
    main()