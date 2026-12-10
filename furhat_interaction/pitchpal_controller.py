from __future__ import annotations

import threading
import time

from furhat.client import FurhatInterface
from perception.expression_ipc import ExpressionIPCServer

from pitchpal_fsm import (
    PitchPalFSM,
    Stage,
    UserChoice,
)


def speak(furhat: FurhatInterface, text: str):
    """Speak through Furhat and also show the text in the terminal."""
    print(f"Furhat: {text}")
    furhat.say(text)


def get_user_choice(answer: str) -> UserChoice:
    """Convert spoken user input into a bounded FSM choice."""
    text = answer.lower().strip()

    if any(word in text for word in ["pause", "wait", "take a break"]):
        return UserChoice.PAUSE

    if any(word in text for word in ["retry", "again", "repeat"]):
        return UserChoice.RETRY

    if any(word in text for word in ["skip", "next question"]):
        return UserChoice.SKIP

    # Check negative support requests before positive support words.
    if any(
        phrase in text
        for phrase in [
            "no help",
            "don't help",
            "do not help",
            "no thanks",
            "don't support",
            "no support",
        ]
    ):
        return UserChoice.DECLINE_SUPPORT

    if any(
        phrase in text
        for phrase in [
            "help",
            "support",
            "yes please",
            "please help",
        ]
    ):
        return UserChoice.SUPPORT

    return UserChoice.CONTINUE


def start_expression_receiver(controller: PitchPalFSM):
    """
    Start the localhost expression receiver in a background thread.

    The webcam perception module sends only:
        - expression label
        - confidence
        - timestamp

    No video, audio, or transcript is transmitted through this IPC channel.
    """

    server = ExpressionIPCServer(
        host="127.0.0.1",
        port=8765,
    )

    server.start()

    def receive_loop():
        try:
            print("[Expression] Waiting for webcam connection...")

            server.accept()

            print("[Expression] Webcam connected.")

            while True:
                message = server.receive()

                if message is None:
                    print("[Expression] Webcam client disconnected.")
                    break

                controller.set_expression(
                    label=message.label,
                    confidence=message.confidence,
                    timestamp=message.timestamp,
                )

                print(
                    "[Expression] "
                    f"label={message.label} "
                    f"confidence={message.confidence:.3f} "
                    f"timestamp={message.timestamp:.3f}"
                )

        except Exception as exc:
            print(f"[Expression] Receiver error: {exc}")

    thread = threading.Thread(
        target=receive_loop,
        daemon=True,
        name="ExpressionReceiver",
    )

    thread.start()

    return server


def supportive_response(
    furhat: FurhatInterface,
    behaviour: str,
):
    """Perform the behavior selected by the FSM."""

    if behaviour == "encouraging_feedback":
        speak(
            furhat,
            "You're doing fine. Take your time and focus on the main point.",
        )

        try:
            furhat.gesture(
                name="Smile",
                intensity=0.5,
                duration=1.0,
            )
        except Exception as exc:
            print(f"[Furhat] Gesture unavailable: {exc}")

    elif behaviour == "simplified_follow_up":
        speak(
            furhat,
            "Let's make that simpler. "
            "What is the main benefit your startup gives the customer?",
        )

    elif behaviour == "clarification_offer":
        speak(
            furhat,
            "Let's clarify that. "
            "Could you explain the key point in one simple sentence?",
        )

    elif behaviour == "optional_pause":
        speak(
            furhat,
            "We can pause for a moment if you'd like.",
        )

        input("\nPress ENTER when you are ready to continue...")

    elif behaviour == "continue_without_support":
        speak(
            furhat,
            "Okay. We'll continue without additional support.",
        )

    elif behaviour == "retry_question":
        speak(
            furhat,
            "No problem. Let's try that question again.",
        )

    elif behaviour == "skip_question":
        speak(
            furhat,
            "Okay. We'll skip that question and move on.",
        )

    elif behaviour == "normal_progression":
        pass

    else:
        print(f"[FSM] Unknown behaviour: {behaviour}")


def ask_question(
    furhat: FurhatInterface,
    controller: PitchPalFSM,
):
    """Ask the current FSM question and receive the user's answer."""

    question = controller.get_current_question()

    if question is None:
        return None

    speak(
        furhat,
        question.text,
    )

    answer = furhat.listen()

    if answer is None:
        return ""

    # Keep the answer in memory only for this interaction.
    # Do not persist raw transcripts.
    return answer.strip()


def handle_question(
    furhat: FurhatInterface,
    controller: PitchPalFSM,
):
    """Process one question, user choice, expression cue, and behavior."""

    question = controller.get_current_question()

    if question is None:
        return

    answer = ask_question(
        furhat,
        controller,
    )

    choice = get_user_choice(answer)

    print(
        f"[Choice] {choice.value}"
    )

    # Explicit user choices always take priority over expression cues.
    if choice != UserChoice.CONTINUE:
        controller.apply_user_choice(choice)

    # ---------------------------------------------------------
    # Explicit PAUSE
    # ---------------------------------------------------------
    if choice == UserChoice.PAUSE:
        supportive_response(
            furhat,
            "optional_pause",
        )

        controller.clear_user_choice()
        return

    # ---------------------------------------------------------
    # Explicit RETRY
    # ---------------------------------------------------------
    if choice == UserChoice.RETRY:
        supportive_response(
            furhat,
            "retry_question",
        )

        controller.clear_user_choice()
        return

    # ---------------------------------------------------------
    # Explicit SKIP
    # ---------------------------------------------------------
    if choice == UserChoice.SKIP:
        supportive_response(
            furhat,
            "skip_question",
        )

        controller.skip_question()
        controller.clear_user_choice()
        return

    # ---------------------------------------------------------
    # Explicit SUPPORT
    # ---------------------------------------------------------
    if choice == UserChoice.SUPPORT:
        supportive_response(
            furhat,
            "encouraging_feedback",
        )

        controller.clear_user_choice()
        return

    # ---------------------------------------------------------
    # Explicit DECLINE SUPPORT
    # ---------------------------------------------------------
    if choice == UserChoice.DECLINE_SUPPORT:
        supportive_response(
            furhat,
            "continue_without_support",
        )

        controller.clear_user_choice()
        return

    # ---------------------------------------------------------
    # No explicit override:
    # Let the expression-aware FSM decide.
    # ---------------------------------------------------------
    now = time.time()

    behaviour = controller.choose_behaviour(
        now,
    )

    print(
        f"[FSM] Behaviour: {behaviour}"
    )

    if behaviour != "normal_progression":
        supportive_response(
            furhat,
            behaviour,
        )


def run_stage(
    furhat: FurhatInterface,
    controller: PitchPalFSM,
):
    """Run all questions belonging to the current FSM stage."""

    print()
    print("=" * 60)
    print(f"[FSM] Stage: {controller.stage.value}")
    print("=" * 60)

    # ---------------------------------------------------------
    # Greeting
    # ---------------------------------------------------------
    if controller.stage == Stage.GREETING:
        speak(
            furhat,
            "Welcome to PitchPal. "
            "I'll help you practise your startup pitch. "
            "Let's begin.",
        )

        return

    # ---------------------------------------------------------
    # Question-based stages
    # ---------------------------------------------------------
    while True:
        question = controller.get_current_question()

        if question is None:
            break

        previous_index = controller.current_question_index

        handle_question(
            furhat,
            controller,
        )

        # -----------------------------------------------------
        # RETRY:
        # Keep the same question.
        # -----------------------------------------------------
        if controller.user_state.user_override == UserChoice.RETRY:
            controller.clear_user_choice()
            continue

        # -----------------------------------------------------
        # If the question was already skipped explicitly,
        # do not advance it a second time.
        # -----------------------------------------------------
        if (
            controller.current_question_index
            != previous_index
        ):
            continue

        # -----------------------------------------------------
        # Normal progression:
        # move to the next question.
        # -----------------------------------------------------
        controller.skip_question()

    speak(
        furhat,
        "Thank you. Let's move to the next part.",
    )


def main():
    furhat = FurhatInterface()
    controller = PitchPalFSM()

    # Initialize before try so cleanup is always safe.
    expression_server = None

    try:
        # -----------------------------------------------------
        # Start expression receiver first.
        # -----------------------------------------------------
        expression_server = start_expression_receiver(
            controller,
        )

        # -----------------------------------------------------
        # Connect to Furhat.
        # -----------------------------------------------------
        furhat.connect()

        furhat.attend_user()

        print()
        print("=" * 60)
        print("PitchPal started.")
        print("Expression IPC: 127.0.0.1:8765")
        print("=" * 60)
        print()

        # -----------------------------------------------------
        # Main FSM loop.
        # -----------------------------------------------------
        while not controller.is_complete():

            run_stage(
                furhat,
                controller,
            )

            if controller.stage == Stage.REFLECTIVE_DEBRIEF:
                speak(
                    furhat,
                    "You've completed the main pitch. "
                    "Now let's reflect on how it went.",
                )

            controller.next_stage()

        # -----------------------------------------------------
        # Session complete.
        # -----------------------------------------------------
        speak(
            furhat,
            "Great work. Your PitchPal session is complete.",
        )

        print()
        print("=" * 60)
        print("PitchPal session complete.")
        print("=" * 60)

    except KeyboardInterrupt:
        print()
        print("[PitchPal] Stopped by user.")

    except Exception as exc:
        print()
        print(f"[PitchPal] Error: {exc}")

    finally:
        # -----------------------------------------------------
        # Close expression IPC safely.
        # -----------------------------------------------------
        if expression_server is not None:
            try:
                expression_server.close()
            except Exception as exc:
                print(
                    f"[Expression] Cleanup error: {exc}"
                )

        # -----------------------------------------------------
        # Disconnect Furhat safely.
        # -----------------------------------------------------
        try:
            furhat.disconnect()
        except Exception as exc:
            print(
                f"[Furhat] Cleanup error: {exc}"
            )

        print("[PitchPal] Shutdown complete.")


if __name__ == "__main__":
    main()