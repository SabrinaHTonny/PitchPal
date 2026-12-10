from enum import Enum

from questions import QUESTIONS


class Stage(Enum):
    GREETING = "greeting"
    HOOK = "hook"
    PROBLEM_SOLUTION = "problem_solution"
    INVESTOR_QA = "investor_qa"
    DEBRIEF = "debrief"
    FINISHED = "finished"


class PitchPalFSM:

    def __init__(self):
        self.stage = Stage.GREETING
        self.question_index = 0

    def current_stage(self):
        return self.stage

    def get_question(self):
        questions = QUESTIONS[self.stage.value]

        if self.question_index >= len(questions):
            self.question_index = 0

        return questions[self.question_index]

    def next(self):
        transitions = {
            Stage.GREETING: Stage.HOOK,
            Stage.HOOK: Stage.PROBLEM_SOLUTION,
            Stage.PROBLEM_SOLUTION: Stage.INVESTOR_QA,
            Stage.INVESTOR_QA: Stage.DEBRIEF,
            Stage.DEBRIEF: Stage.FINISHED,
        }

        if self.stage in transitions:
            self.stage = transitions[self.stage]

        self.question_index = 0

        return self.stage

    def repeat_question(self):
        return self.get_question()

    def is_finished(self):
        return self.stage == Stage.FINISHED