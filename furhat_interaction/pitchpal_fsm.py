from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class Stage(Enum):
    GREETING = "Greeting"
    HOOK = "Hook"
    PROBLEM_SOLUTION = "Problem/Solution"
    INVESTOR_QA = "Investor Q&A"
    REFLECTIVE_DEBRIEF = "Reflective Debrief"
    COMPLETE = "Complete"


class UserChoice(Enum):
    CONTINUE = "continue"
    SUPPORT = "support"
    DECLINE_SUPPORT = "decline_support"
    PAUSE = "pause"
    RETRY = "retry"
    SKIP = "skip"


@dataclass
class ExpressionEstimate:
    """
    Metadata only.

    No image, video, audio, or transcript is stored here.
    """

    label: str
    confidence: float
    timestamp: float


@dataclass
class UserState:
    user_override: Optional[UserChoice] = None

    support_requested: bool = False
    support_declined: bool = False
    pause_requested: bool = False

    expression: Optional[ExpressionEstimate] = None


@dataclass
class Question:
    key: str
    text: str
    follow_up: str
    clarification: str


@dataclass
class PitchPalFSM:
    """
    Deterministic PitchPal interaction controller.

    Explicit user choices have priority over facial-expression cues.
    Facial expressions are treated only as uncertain contextual signals.
    """

    stage: Stage = Stage.GREETING
    user_state: UserState = field(default_factory=UserState)

    questions: Dict[Stage, List[Question]] = field(
        default_factory=lambda: {

            Stage.HOOK: [
                Question(
                    key="hook",
                    text="Give me the main hook of your startup pitch.",
                    follow_up=(
                        "Try explaining in one simple sentence "
                        "why someone should care about your idea."
                    ),
                    clarification=(
                        "Could you explain what makes your idea "
                        "interesting or different?"
                    ),
                )
            ],

            Stage.PROBLEM_SOLUTION: [
                Question(
                    key="problem",
                    text="What important problem are you solving?",
                    follow_up=(
                        "Can you describe the problem using "
                        "a simple real-world example?"
                    ),
                    clarification=(
                        "Who experiences this problem, "
                        "and why does it matter?"
                    ),
                ),
                Question(
                    key="solution",
                    text="How does your product or service solve that problem?",
                    follow_up=(
                        "Can you explain how your solution "
                        "helps the customer?"
                    ),
                    clarification=(
                        "What exactly does your product do "
                        "for the customer?"
                    ),
                ),
            ],

            Stage.INVESTOR_QA: [
                Question(
                    key="customer",
                    text="Who is your target customer?",
                    follow_up=(
                        "Can you describe your ideal customer "
                        "more specifically?"
                    ),
                    clarification=(
                        "Who would actually pay for your product?"
                    ),
                ),
                Question(
                    key="competition",
                    text=(
                        "Who are your main competitors, "
                        "and what makes you different?"
                    ),
                    follow_up=(
                        "What is your strongest advantage "
                        "over existing alternatives?"
                    ),
                    clarification=(
                        "What can your startup do that "
                        "competitors cannot easily do?"
                    ),
                ),
                Question(
                    key="business_model",
                    text="How will your startup make money?",
                    follow_up=(
                        "What would customers actually pay for?"
                    ),
                    clarification=(
                        "What is your main source of revenue?"
                    ),
                ),
            ],

            Stage.REFLECTIVE_DEBRIEF: [
                Question(
                    key="reflection",
                    text=(
                        "Looking back at your pitch, "
                        "what part do you think went best?"
                    ),
                    follow_up=(
                        "What would you like to improve "
                        "the next time you pitch?"
                    ),
                    clarification=(
                        "Which part of your pitch felt "
                        "most difficult?"
                    ),
                )
            ],
        }
    )

    current_question_index: int = 0

    # ---------------------------------------------------------
    # Expression handling
    # ---------------------------------------------------------

    def set_expression(
        self,
        label: str,
        confidence: float,
        timestamp: float,
    ) -> None:

        confidence = max(0.0, min(1.0, confidence))

        self.user_state.expression = ExpressionEstimate(
            label=label,
            confidence=confidence,
            timestamp=timestamp,
        )

    def clear_expression(self) -> None:
        self.user_state.expression = None

    def expression_is_reliable(
        self,
        now: float,
        confidence_threshold: float = 0.70,
        max_age_seconds: float = 0.50,
    ) -> bool:

        expression = self.user_state.expression

        if expression is None:
            return False

        age = now - expression.timestamp

        return (
            expression.confidence >= confidence_threshold
            and 0 <= age <= max_age_seconds
        )

    # ---------------------------------------------------------
    # User choices
    # ---------------------------------------------------------

    def apply_user_choice(self, choice: UserChoice) -> None:

        self.user_state.user_override = choice

        if choice == UserChoice.SUPPORT:
            self.user_state.support_requested = True
            self.user_state.support_declined = False

        elif choice == UserChoice.DECLINE_SUPPORT:
            self.user_state.support_declined = True
            self.user_state.support_requested = False

        elif choice == UserChoice.PAUSE:
            self.user_state.pause_requested = True

    def clear_user_choice(self) -> None:
        self.user_state.user_override = None

    # ---------------------------------------------------------
    # Support decision
    # ---------------------------------------------------------

    def decide_support(self, now: float) -> bool:

        # Explicit user override always wins.
        if self.user_state.support_declined:
            return False

        if self.user_state.support_requested:
            return True

        # No reliable facial information -> no automatic support.
        if not self.expression_is_reliable(now):
            return False

        expression = self.user_state.expression

        if expression is None:
            return False

        return expression.label in {
            "sad",
            "fear",
            "angry",
        }

    # ---------------------------------------------------------
    # Behaviour selection
    # ---------------------------------------------------------

    def choose_behaviour(self, now: float) -> str:

        override = self.user_state.user_override

        if override == UserChoice.PAUSE:
            return "optional_pause"

        if override == UserChoice.RETRY:
            return "retry_question"

        if override == UserChoice.SKIP:
            return "skip_question"

        if override == UserChoice.SUPPORT:
            return "encouraging_feedback"

        if override == UserChoice.DECLINE_SUPPORT:
            return "continue_without_support"

        if self.decide_support(now):

            expression = self.user_state.expression

            if expression is not None:

                if expression.label == "fear":
                    return "simplified_follow_up"

                if expression.label == "sad":
                    return "encouraging_feedback"

                if expression.label == "angry":
                    return "clarification_offer"

            return "encouraging_feedback"

        return "normal_progression"

    # ---------------------------------------------------------
    # Question handling
    # ---------------------------------------------------------

    def get_current_questions(self) -> List[Question]:

        return self.questions.get(self.stage, [])

    def get_current_question(self) -> Optional[Question]:

        questions = self.get_current_questions()

        if not questions:
            return None

        if self.current_question_index >= len(questions):
            return None

        return questions[self.current_question_index]

    def retry_question(self) -> Optional[Question]:

        return self.get_current_question()

    def skip_question(self) -> Optional[Question]:

        questions = self.get_current_questions()

        if not questions:
            return None

        self.current_question_index += 1

        return self.get_current_question()

    def reset_question_index(self) -> None:

        self.current_question_index = 0

    # ---------------------------------------------------------
    # Stage transitions
    # ---------------------------------------------------------

    def next_stage(self) -> Stage:

        transitions = {
            Stage.GREETING: Stage.HOOK,
            Stage.HOOK: Stage.PROBLEM_SOLUTION,
            Stage.PROBLEM_SOLUTION: Stage.INVESTOR_QA,
            Stage.INVESTOR_QA: Stage.REFLECTIVE_DEBRIEF,
            Stage.REFLECTIVE_DEBRIEF: Stage.COMPLETE,
        }

        self.stage = transitions.get(
            self.stage,
            Stage.COMPLETE,
        )

        self.reset_question_index()

        return self.stage

    def current_stage_name(self) -> str:

        return self.stage.value

    def is_complete(self) -> bool:

        return self.stage == Stage.COMPLETE