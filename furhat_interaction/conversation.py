from furhat.client import FurhatInterface

from pitch_evaluator import PitchEvaluator, print_results


QUESTIONS = [
    (
        "startup_idea",
        "Let's start with the big idea. What is your startup about?"
    ),
    (
        "target_customer",
        "Who is your target customer?"
    ),
    (
        "problem",
        "What important problem are you solving for them?"
    ),
    (
        "solution",
        "How does your product or service solve that problem?"
    ),
    (
        "competition",
        "Who are your main competitors, and what makes your idea different?"
    ),
    (
        "business_model",
        "How will your startup make money?"
    ),
    (
        "pitch",
        "Finally, give me your best thirty second pitch."
    ),
]


def ask_question(furhat, question):
    furhat.say(question)

    answer = furhat.listen()

    if answer is None:
        return ""

    return str(answer).strip()


def main():
    furhat = FurhatInterface()
    evaluator = PitchEvaluator()

    answers = {}

    try:
        # ---------------------------------------------------------
        # Connect
        # ---------------------------------------------------------

        furhat.connect()
        furhat.attend_user()

        # ---------------------------------------------------------
        # Welcome
        # ---------------------------------------------------------

        furhat.say(
            "Hello! Welcome to PitchPal."
        )

        furhat.say(
            "I am your startup pitch coach."
        )

        furhat.say(
            "I will ask you a few questions about your startup."
        )

        furhat.say(
            "Take your time and answer naturally."
        )

        # ---------------------------------------------------------
        # Interview
        # ---------------------------------------------------------

        for key, question in QUESTIONS:

            print()
            print("--------------------------------")
            print(f"QUESTION: {question}")
            print("--------------------------------")

            answer = ask_question(
                furhat,
                question
            )

            answers[key] = answer

            print(f"ANSWER: {answer}")

            furhat.say(
                "Thank you. I have noted that."
            )

        # ---------------------------------------------------------
        # Evaluate pitch
        # ---------------------------------------------------------

        print()
        print("Evaluating your pitch...")

        scores = evaluator.evaluate(answers)

        feedback = evaluator.get_feedback(scores)

        # ---------------------------------------------------------
        # Print results
        # ---------------------------------------------------------

        print_results(
            scores,
            feedback
        )

        # ---------------------------------------------------------
        # Furhat gives result
        # ---------------------------------------------------------

        furhat.say(
            "Great job. You have completed your PitchPal interview."
        )

        furhat.say(
            f"Your PitchPal score is {scores.percentage} percent."
        )

        furhat.say(
            f"Your strongest area is your "
            f"{_strongest_category(scores)}."
        )

        furhat.say(
            f"Your biggest area for improvement is your "
            f"{_weakest_category(scores)}."
        )

        furhat.say(
            _final_message(scores)
        )

        furhat.say(
            "Thank you for practicing your pitch with PitchPal."
        )

    except Exception as exc:
        print(f"[PitchPal ERROR] {exc}")

    finally:
        furhat.disconnect()


def _strongest_category(scores):
    categories = {
        "problem": scores.problem,
        "customer definition": scores.customer,
        "solution": scores.solution,
        "competition": scores.competition,
        "business model": scores.business_model,
        "pitch delivery": scores.pitch,
    }

    return max(
        categories,
        key=categories.get
    )


def _weakest_category(scores):
    categories = {
        "problem": scores.problem,
        "customer definition": scores.customer,
        "solution": scores.solution,
        "competition": scores.competition,
        "business model": scores.business_model,
        "pitch delivery": scores.pitch,
    }

    return min(
        categories,
        key=categories.get
    )


def _final_message(scores):
    if scores.percentage >= 85:
        return (
            "Excellent work. Your pitch is looking "
            "strong and investor ready."
        )

    if scores.percentage >= 70:
        return (
            "Good work. You have a strong foundation, "
            "but there are still areas we can improve."
        )

    if scores.percentage >= 50:
        return (
            "You have a promising idea. "
            "Let's work on making your pitch clearer and stronger."
        )

    return (
        "You have the beginning of an idea. "
        "Let's keep practicing and develop your pitch further."
    )


if __name__ == "__main__":
    main()