# Furhat Interaction Subsystem

## Overview

This repository contains the **Furhat Interaction Subsystem** for a socially adaptive startup pitch coach.

The subsystem manages the interaction between the user and the Furhat robot during a startup pitch. It provides a structured interaction flow, controls the current interaction state, selects questions from a bounded question bank, and triggers adaptive verbal and non-verbal behaviours.

The interaction controller is designed to be **deterministic** and does not require an LLM for interaction control.

---

## Architecture

The interaction subsystem can be viewed as the following pipeline:

```text
                    ┌──────────────────┐
                    │      User        │
                    └────────┬─────────┘
                             │
                      Speech / Choices
                             │
                             ▼
                  ┌─────────────────────┐
                  │ Interaction         │
                  │ Controller          │
                  └──────────┬──────────┘
                             │
             ┌───────────────┼────────────────┐
             │               │                │
             ▼               ▼                ▼
        FSM State       Affect Estimate   Question Bank
             │               │                │
             └───────────────┼────────────────┘
                             ▼
                  ┌─────────────────────┐
                  │ Adaptive Behaviour  │
                  └──────────┬──────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
        Verbal Response              Non-verbal Response
              │                             │
              ▼                             ▼
           Speech                    Gestures / Expressions
              │                             │
              └──────────────┬──────────────┘
                             ▼
                          Furhat
```

---

## Interaction State Machine

The interaction is organized as a finite-state flow.

```text
GREETING
    │
    ▼
HOOK
    │
    ▼
PROBLEM / SOLUTION
    │
    ▼
INVESTOR Q&A
    │
    ▼
REFLECTIVE DEBRIEF
```

Each stage represents a specific part of the startup pitch.

### States

| State | Purpose |
|---|---|
| `GREETING` | Start the interaction and introduce the session |
| `HOOK` | User presents the startup hook |
| `PROBLEM_SOLUTION` | User explains the problem and proposed solution |
| `INVESTOR_QA` | User responds to investor-style questions |
| `REFLECTIVE_DEBRIEF` | User reflects on the pitch experience |

The exact state names can be adapted to match the implementation.

---

## Controller Inputs

The controller receives several types of information.

### 1. User Input

The primary input is information provided by the user:

- Speech
- User choices
- Responses to questions

### 2. Current FSM State

The controller maintains the current stage of the interaction.

For example:

```text
GREETING
HOOK
PROBLEM_SOLUTION
INVESTOR_QA
REFLECTIVE_DEBRIEF
```

The current state determines which interaction behaviour should be available.

### 3. Affect Estimate

The controller can use the latest **valid affect estimate** when available.

The affect information is treated as supporting information for adaptation rather than as a mandatory dependency.

### 4. Confidence and Timestamp

Each affect estimate can be associated with:

- Confidence
- Timestamp

These values can be used to determine whether the estimate is sufficiently reliable and current.

---

## Deterministic Interaction

The interaction controller is designed to behave deterministically.

Instead of allowing an LLM to decide the complete interaction flow, the system uses:

- A finite-state interaction structure
- A bounded question bank
- Explicit transition logic
- Defined adaptive behaviours

This provides predictable behaviour and makes the interaction easier to test and debug.

---

## Question Bank

The system uses a bounded question bank for the interaction.

Questions are selected according to the current interaction stage.

For example:

```text
Current state:
    INVESTOR_QA

        ↓

Select question from:
    Investor Question Bank

        ↓

Present question

        ↓

Receive user response

        ↓

Continue / adapt / transition
```

A bounded question bank helps keep the interaction within the intended scope.

---

## Adaptive Behaviour

Adaptive behaviour refers to changes in the interaction based on the available context.

Possible behaviours include:

- Encouraging feedback
- Simplified follow-up questions
- Optional pauses
- Clarification offers
- Supportive head gestures
- Context-appropriate facial expressions

### Example

```text
User response
      │
      ▼
Controller evaluates context
      │
      ├── Normal interaction
      │
      └── Support may be useful
                 │
                 ▼
          Adaptive behaviour
```

---

## Expressions and Gestures

Non-verbal behaviour is used to make Furhat's interaction more socially appropriate.

Examples include:

- Facial expressions
- Head movements
- Supportive nodding
- Other context-appropriate gestures

These behaviours are outputs of the interaction controller and complement the verbal response.

### Difference Between Adaptation and Expression

**Adaptive behaviour** describes how the system changes its interaction.

**Expression/gesture** describes the visible behaviour produced by Furhat.

For example:

```text
Adaptive behaviour:
Simplify the follow-up question

Expression:
Furhat nods while listening
```

An expression can therefore be part of an adaptive response, but the two concepts are not identical.

---

## Affect Handling

Affect information is treated as an optional input.

The system should distinguish between:

```text
Valid affect estimate
        │
        ▼
Can be used for adaptation
```

and:

```text
Missing / stale / unreliable estimate
        │
        ▼
Do not depend on affect
        │
        ▼
Continue using task + speech interaction
```

This prevents an unavailable affect estimate from stopping the interaction.

---

## Safety and Fallback Behaviour

The interaction follows a **user-first** approach.

The user can accept or decline support.

If affect information is unavailable or unreliable, the controller falls back to the core interaction.

### Fallback logic

```text
Affect estimate available?
          │
      ┌───┴───┐
     YES      NO
      │        │
      ▼        ▼
Check       Use task +
validity    speech input
      │
      ▼
Use only if
reliable/current
```

The interaction therefore remains functional even when affect information cannot be used.

---

## Turn Boundaries

State information is queried at **turn boundaries**.

This helps keep the interaction synchronized and reduces the possibility of stream desynchronization between interaction components.

Conceptually:

```text
User turn
   │
   ▼
Process input
   │
   ▼
Update / query state
   │
   ▼
Generate response
   │
   ▼
Furhat response
   │
   ▼
Next turn
```

---

## Main Components

The subsystem can be divided into the following conceptual components:

```text
Interaction Controller
│
├── State Management
│
├── User Input Handling
│
├── Question Bank
│
├── Affect Input Handling
│
├── Adaptive Behaviour
│
├── Speech Response
│
├── Facial Expressions
│
└── Gestures
```



---

## Repository Structure

A suggested structure is:

```text
.
├── README.md
├── src/
│   ├── interaction/
│   │   ├── controller/
│   │   ├── states/
│   │   ├── questions/
│   │   ├── behaviours/
│   │   └── safety/
│   │
│   └── furhat/
│       ├── speech/
│       ├── gestures/
│       └── expressions/
│
├── tests/
│   ├── interaction/
│   ├── states/
│   └── safety/
│
└── resources/
    └── questions/
```

---

## Interaction Lifecycle

A typical interaction follows this lifecycle:

```text
1. Start session
       ↓
2. Initialize interaction state
       ↓
3. Greeting
       ↓
4. Receive user input
       ↓
5. Process current state
       ↓
6. Select appropriate response
       ↓
7. Apply adaptive behaviour if required
       ↓
8. Generate Furhat speech / gesture / expression
       ↓
9. Transition to next state
       ↓
10. Repeat until debrief
```

---

## Design Goals

The interaction subsystem is designed around the following goals:

### Deterministic

The interaction flow should be predictable and reproducible.

### Modular

State management, questions, adaptive behaviours, and Furhat outputs should remain logically separated.

### Adaptive

The system should be able to provide different levels of support depending on the available interaction information.

### Robust

Missing or unreliable affect information should not prevent the core interaction from continuing.

### User-first

The user should remain in control of whether support is accepted.

---

## Testing Considerations

Important interaction cases to test include:

- Normal progression through all FSM states
- Invalid or unexpected user input
- Missing affect information
- Stale affect information
- Low-confidence affect estimates
- User declining support
- Transition between interaction stages
- Question selection
- Correct triggering of gestures and expressions
- State synchronization at turn boundaries

---

## Key Principles

The subsystem can be summarized as:

```text
Structured
    +
Deterministic
    +
Adaptive
    +
User-first
    =
Furhat Interaction Subsystem
```

The main objective is to provide a controlled startup-pitch interaction while allowing Furhat to respond in a socially adaptive and supportive manner.
