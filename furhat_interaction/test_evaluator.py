from pitch_evaluator import PitchEvaluator, print_results


def main():
    answers = {
        "problem": (
            "University students struggle to find affordable "
            "housing near their campus."
        ),
        "target_customer": (
            "Our main customers are university students "
            "who need affordable accommodation."
        ),
        "solution": (
            "Our application connects students with verified "
            "affordable housing options near universities."
        ),
        "competition": (
            "Existing housing websites are general purpose. "
            "We focus specifically on university students."
        ),
        "business_model": (
            "We make money by charging property owners "
            "a small fee for successful listings."
        ),
        "pitch": (
            "PitchPal Housing helps university students find "
            "affordable verified housing near their campus."
        ),
    }

    evaluator = PitchEvaluator()

    scores = evaluator.evaluate(answers)

    feedback = evaluator.get_feedback(scores)

    print_results(scores, feedback)


if __name__ == "__main__":
    main()