from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class PitchScore:
    problem: int
    customer: int
    solution: int
    competition: int
    business_model: int
    pitch: int

    @property
    def total(self) -> int:
        return (
            self.problem
            + self.customer
            + self.solution
            + self.competition
            + self.business_model
            + self.pitch
        )

    @property
    def percentage(self) -> int:
        return round((self.total / 60) * 100)


class PitchEvaluator:
    """
    Evaluates a startup pitch using simple rule-based scoring.

    Each category receives a score from 1 to 10.
    """

    def evaluate(self, answers: Dict[str, str]) -> PitchScore:
        return PitchScore(
            problem=self._score_answer(
                answers.get("problem", "")
            ),
            customer=self._score_answer(
                answers.get("target_customer", "")
            ),
            solution=self._score_answer(
                answers.get("solution", "")
            ),
            competition=self._score_answer(
                answers.get("competition", "")
            ),
            business_model=self._score_answer(
                answers.get("business_model", "")
            ),
            pitch=self._score_answer(
                answers.get("pitch", "")
            ),
        )

    def _score_answer(self, answer: str) -> int:
        """
        Basic scoring based on answer quality.

        This is intentionally simple for the first MVP.
        Later we can replace this with an AI evaluator.
        """

        if not answer:
            return 1

        words = answer.split()
        word_count = len(words)

        if word_count < 5:
            return 3

        if word_count < 10:
            return 5

        if word_count < 20:
            return 7

        if word_count < 35:
            return 8

        return 9

    def get_feedback(self, scores: PitchScore) -> str:
        """
        Generate simple feedback based on the scores.
        """

        feedback = []

        categories = {
            "problem": scores.problem,
            "customer": scores.customer,
            "solution": scores.solution,
            "competition": scores.competition,
            "business model": scores.business_model,
            "pitch": scores.pitch,
        }

        weakest_category = min(
            categories,
            key=categories.get,
        )

        strongest_category = max(
            categories,
            key=categories.get,
        )

        feedback.append(
            f"Your strongest area is your {strongest_category}."
        )

        feedback.append(
            f"Your biggest area for improvement is your "
            f"{weakest_category}."
        )

        if scores.percentage >= 85:
            feedback.append(
                "Excellent pitch. Your idea is communicated clearly."
            )
        elif scores.percentage >= 70:
            feedback.append(
                "Good pitch. You have a strong foundation, "
                "but there are areas that could be clearer."
            )
        elif scores.percentage >= 50:
            feedback.append(
                "You have a promising idea, but your pitch "
                "needs more development."
            )
        else:
            feedback.append(
                "Your idea needs more development before "
                "it is ready for an investor pitch."
            )

        return " ".join(feedback)


def print_results(scores: PitchScore, feedback: str):
    """
    Display PitchPal results in the terminal.
    """

    print()
    print("=" * 42)
    print("           PITCHPAL RESULTS")
    print("=" * 42)

    print(f"Problem clarity       {scores.problem:>2}/10")
    print(f"Customer definition   {scores.customer:>2}/10")
    print(f"Solution              {scores.solution:>2}/10")
    print(f"Competition           {scores.competition:>2}/10")
    print(f"Business model        {scores.business_model:>2}/10")
    print(f"Pitch                  {scores.pitch:>2}/10")

    print("-" * 42)

    print(
        f"TOTAL                 {scores.total:>2}/60"
    )

    print(
        f"SCORE                  {scores.percentage}%"
    )

    print("-" * 42)

    print("FEEDBACK:")
    print(feedback)

    print("=" * 42)
    print()