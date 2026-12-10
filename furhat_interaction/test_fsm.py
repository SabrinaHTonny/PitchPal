import time

from pitchpal_fsm import (
    PitchPalFSM,
    Stage,
    UserChoice,
)


def main():

    controller = PitchPalFSM()

    print("=" * 50)
    print("PITCHPAL FSM TEST")
    print("=" * 50)

    # --------------------------------------------------
    # 1. Initial stage
    # --------------------------------------------------

    print("\nInitial stage:")
    print(controller.current_stage_name())

    assert controller.stage == Stage.GREETING

    # --------------------------------------------------
    # 2. Stage transition
    # --------------------------------------------------

    controller.next_stage()

    print("\nAfter transition:")
    print(controller.current_stage_name())

    assert controller.stage == Stage.HOOK

    # --------------------------------------------------
    # 3. Question bank
    # --------------------------------------------------

    question = controller.get_current_question()

    print("\nCurrent question:")
    print(question.text)

    assert question is not None

    # --------------------------------------------------
    # 4. Reliable facial expression
    # --------------------------------------------------

    now = time.time()

    controller.set_expression(
        label="sad",
        confidence=0.90,
        timestamp=now,
    )

    print("\nExpression reliable:")
    print(controller.expression_is_reliable(now))

    assert controller.expression_is_reliable(now)

    # --------------------------------------------------
    # 5. Automatic support
    # --------------------------------------------------

    print("\nAutomatic support decision:")
    print(controller.decide_support(now))

    assert controller.decide_support(now)

    # --------------------------------------------------
    # 6. User declines support
    # --------------------------------------------------

    controller.apply_user_choice(
        UserChoice.DECLINE_SUPPORT
    )

    print("\nAfter user declines support:")
    print(controller.decide_support(now))

    assert not controller.decide_support(now)

    # --------------------------------------------------
    # 7. User override wins
    # --------------------------------------------------

    controller.apply_user_choice(
        UserChoice.SUPPORT
    )

    print("\nAfter user explicitly requests support:")
    print(controller.decide_support(now))

    assert controller.decide_support(now)

    # --------------------------------------------------
    # 8. Behaviour selection
    # --------------------------------------------------

    behaviour = controller.choose_behaviour(now)

    print("\nSelected behaviour:")
    print(behaviour)

    assert behaviour == "encouraging_feedback"

    # --------------------------------------------------
    # 9. Pause
    # --------------------------------------------------

    controller.apply_user_choice(
        UserChoice.PAUSE
    )

    print("\nPause behaviour:")
    print(controller.choose_behaviour(now))

    assert controller.choose_behaviour(now) == "optional_pause"

    # --------------------------------------------------
    # 10. Retry
    # --------------------------------------------------

    controller.apply_user_choice(
        UserChoice.RETRY
    )

    print("\nRetry behaviour:")
    print(controller.choose_behaviour(now))

    assert controller.choose_behaviour(now) == "retry_question"

    # --------------------------------------------------
    # 11. Skip
    # --------------------------------------------------

    controller.apply_user_choice(
        UserChoice.SKIP
    )

    print("\nSkip behaviour:")
    print(controller.choose_behaviour(now))

    assert controller.choose_behaviour(now) == "skip_question"

    # --------------------------------------------------
    # 12. Stale expression
    # --------------------------------------------------

    old_time = time.time() - 2.0

    controller.set_expression(
        label="sad",
        confidence=0.95,
        timestamp=old_time,
    )

    current_time = time.time()

    print("\nStale expression reliable:")
    print(controller.expression_is_reliable(current_time))

    assert not controller.expression_is_reliable(current_time)

    # --------------------------------------------------
    # 13. Stage progression
    # --------------------------------------------------

    controller.clear_user_choice()

    print("\nStage progression:")

    while not controller.is_complete():

        next_stage = controller.next_stage()

        print(" ->", next_stage.value)

    assert controller.stage == Stage.COMPLETE

    print("\n" + "=" * 50)
    print("ALL FSM TESTS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    main()