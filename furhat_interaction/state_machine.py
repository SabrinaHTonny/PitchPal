
from enum import Enum


# Define the five stages of PitchPal
class PitchStage(Enum):

    GREETING = 1
    HOOK = 2
    PROBLEM_SOLUTION = 3
    INVESTOR_QA = 4
    REFLECTIVE_DEBRIEF = 5


# Control the conversation stages
class PitchFSM:

    def __init__(self):
        self.current_stage = PitchStage.GREETING

    def next_stage(self):

        transitions = {
            PitchStage.GREETING: PitchStage.HOOK,
            PitchStage.HOOK: PitchStage.PROBLEM_SOLUTION,
            PitchStage.PROBLEM_SOLUTION: PitchStage.INVESTOR_QA,
            PitchStage.INVESTOR_QA: PitchStage.REFLECTIVE_DEBRIEF
        }

        if self.current_stage in transitions:
            self.current_stage = transitions[self.current_stage]

        return self.current_stage

    def get_current_stage(self):
        return self.current_stage


# Test the FSM
if __name__ == "__main__":

    pitch = PitchFSM()

    print("Welcome to PitchPal!")
    print("Starting conversation...\n")

    print("Current stage:", pitch.get_current_stage().name)

    while pitch.get_current_stage() != PitchStage.REFLECTIVE_DEBRIEF:

        next_stage = pitch.next_stage()

        print("Moving to:", next_stage.name)

    print("\nPitch conversation stages completed!")
