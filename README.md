PitchPal – Furhat Interaction Subsystem
Overview
PitchPal is a socially adaptive startup pitch coach built around a Furhat virtual robot. The system helps users rehearse a startup pitch through a structured conversation, investor-style questions, optional support, and a reflective debrief.
My main responsibility in the project is the Furhat Interaction Subsystem. This subsystem controls the dialogue flow, Furhat's speech and gestures, adaptive support behaviour, user overrides, and recovery when affective information is unavailable or unreliable.
The interaction controller is implemented as a deterministic Python finite-state machine (FSM). It combines:
•	User speech and choices
•	Current dialogue stage
•	Facial-expression estimates from the perception subsystem
•	Confidence and timestamp information
•	Furhat speech and gestures
The system does not require an LLM to control the conversation. The dialogue remains bounded and predictable through a predefined question bank and FSM.
 
My Contribution
My work focuses on the Furhat interaction and dialogue controller:
•	Implemented the 5-stage dialogue FSM
•	Designed the interaction flow for Furhat
•	Implemented Furhat speech and social gestures
•	Added adaptive support behaviours
•	Added user-priority and override handling
•	Added fallback behaviour for missing, low-confidence, or stale affective cues
•	Designed recovery paths such as retries and clarification
•	Connected interaction decisions with timestamped affective states
•	Tested FSM transitions and recovery behaviour
•	Performed live integration testing with Furhat
 
Interaction Architecture
The interaction subsystem follows this general pipeline:
User
 │
 │ Speech / Choice
 ▼
┌──────────────────────┐
│   Python Controller   │
│                      │
│     5-Stage FSM      │
└──────────┬───────────┘
           │
           ├─────────────── User speech / choices
           │
           └─────────────── Affective state
                            │
                            ▼
                 ┌────────────────────┐
                 │ Confidence /        │
                 │ Freshness Check     │
                 └─────────┬──────────┘
                           │
                    ┌──────┴──────┐
                    │             │
                 Reliable      Unavailable
                    │             │
                    ▼             ▼
             Adaptive support   Normal
                    │          interaction
                    └──────┬──────┘
                           ▼
                  ┌─────────────────┐
                  │      Furhat     │
                  │ Speech/Gesture  │
                  └────────┬────────┘
                           │
                           ▼
                    Next dialogue state
 
5-Stage Dialogue FSM
PitchPal uses five predefined interaction stages.
1. Greeting
Furhat welcomes the user and introduces the pitch rehearsal.
The greeting can also be used to establish the initial interaction context and check that the user is ready.
2. Hook
The user presents the startup idea and practices the opening hook.
Furhat asks a bounded set of questions related to the pitch opening.
3. Problem / Solution
The user explains the problem and proposed solution.
Furhat asks follow-up questions to help the user clarify the value proposition.
4. Investor Q&A
Furhat takes the role of an investor and asks predefined investor-style questions.
The user can answer, retry, request clarification, or receive optional support.
5. Reflective Debrief
The system finishes the rehearsal with a reflection stage.
The user can reflect on their performance and the interaction ends in a controlled way.
 
Adaptive Behaviour
The interaction controller can use facial-expression information supplied by the perception subsystem.
The affective state contains information such as:
label
confidence
timestamp
The controller does not blindly react to every prediction.
Before using an affective cue, it checks whether the estimate is sufficiently reliable and recent.
For example:
Affective estimate
       │
       ▼
Is confidence sufficient?
       │
       ├── No ──► Ignore cue
       │
       ▼
Is estimate fresh?
       │
       ├── No ──► Ignore cue
       │
       ▼
Use cue as additional interaction context
This prevents an old or uncertain facial-expression prediction from unexpectedly changing the conversation.
 
Supported Adaptive Behaviours
The project specification defines six main adaptive behaviours:
1.	Encouraging feedback
2.	Simplified follow-up questions
3.	Optional pauses
4.	Clarification offers
5.	Supportive head gestures
6.	Context-appropriate facial expressions
The behaviour depends on the current dialogue stage and the available interaction information.
For example, if the system receives a reliable cue suggesting that the user may be nervous, Furhat can offer additional support or simplify a follow-up question.
Importantly, support is optional. The user remains in control and can accept or decline the offered assistance.
 
User Overrides
User choices have priority over automatic adaptation.
For example:
System detects possible difficulty
            │
            ▼
     Offer optional support
            │
       ┌────┴────┐
       │         │
     Accept    Decline
       │         │
       ▼         ▼
   Give help   Continue
               normally
The system should never force an adaptive behaviour simply because an expression estimate suggests that support may be useful.
 
Missing and Stale Affective Cues
Facial-expression estimates are treated as unavailable when they are:
•	Missing
•	Low confidence
•	Stale
•	Invalid because of unreliable face detection
In these situations, the dialogue controller falls back to normal speech and task logic.
Therefore:
No reliable facial cue
        │
        ▼
Do not stop the conversation
        │
        ▼
Continue using FSM + speech + user choices
This makes the interaction robust to webcam problems, temporary perception failures, and asynchronous processing.
 
Timestamped Interaction
The perception and interaction components can operate asynchronously.
To reduce stream desynchronization, affective states are associated with timestamps and the interaction controller queries the latest appropriate state at dialogue turn boundaries.
Conceptually:
Perception
   │
   │ timestamp + affect + confidence
   ▼
Local State Queue
   │
   │ queried at turn boundary
   ▼
Interaction Controller
   │
   ▼
Furhat
This prevents the controller from reacting to an outdated expression estimate.
 
Furhat Behaviours
Furhat provides the physical and social output of the interaction controller.
Depending on the dialogue decision, the controller can produce:
•	Spoken responses
•	Questions
•	Encouragement
•	Clarification
•	Supportive head movements
•	Facial expressions
•	Pauses
The Python controller determines what should happen, while Furhat provides the spoken and non-verbal interaction.
 
Example Interaction
Furhat:
"Tell me about the problem your startup is solving."

User:
"Students have difficulty finding affordable housing..."

Perception:
Affective estimate = Fear
Confidence = reliable
Timestamp = fresh

Controller:
Current stage = Problem/Solution

Decision:
Offer optional support

Furhat:
"Would you like me to break that question down?"

User:
"Yes."

Furhat:
"Sure. What specific problem do students face
when looking for affordable housing?"
If the user declines:
Furhat:
"Would you like me to break that question down?"

User:
"No."

Furhat:
"No problem. Let's continue."
The user remains in control of the interaction.
 
Recovery Behaviour
The controller is designed to recover from common interaction problems rather than becoming stuck.
Examples include:
•	Repeating a question
•	Asking for clarification
•	Retrying an interaction
•	Continuing without an unavailable affective cue
•	Declining optional support
•	Pausing and resuming
•	Handling speech-recognition failures
•	Stopping the session
These behaviours are part of the FSM and are tested independently.
 
Testing
The interaction subsystem is tested using predefined FSM and integration scenarios.
Important test cases include:
•	Normal FSM transitions
•	Invalid or unexpected input
•	Repeated questions
•	Clarification requests
•	Retry behaviour
•	Optional support accepted
•	Optional support declined
•	Missing affective cue
•	Stale affective cue
•	Low-confidence affective cue
•	Pause and resume
•	Stop behaviour
•	Speech-recognition failures
•	User-priority/override behaviour
The project target is 100% passing predefined FSM transition, recovery, and user-priority tests, together with planned live integration runs.
 
Privacy
The interaction system is designed to avoid storing raw video, audio, or transcripts by default.
Interaction logs contain information such as:
•	Dialogue stage transitions
•	User choices
•	Support events
•	Expression metadata
rather than raw webcam or audio recordings.
 
Repository Structure
A possible structure for the Furhat interaction component is:
PitchPal/
│
├── main.py
│
├── interaction/
│   ├── __init__.py
│   ├── fsm.py
│   ├── states.py
│   ├── questions.py
│   ├── behavior.py
│   └── overrides.py
│
├── furhat/
│   ├── __init__.py
│   └── client.py
│
├── perception/
│   ├── __init__.py
│   └── affect_state.py
│
└── tests/
    ├── test_fsm.py
    ├── test_behavior.py
    └── test_overrides.py
 
Overall System
The complete PitchPal system combines two main parts:
              ┌─────────────────────┐
              │       Webcam        │
              └──────────┬──────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │ Perception Module   │
              │ DINOv2 + classifier │
              └──────────┬──────────┘
                         │
                affect + confidence
                + timestamp
                         │
                         ▼
User Speech ─────► ┌─────────────────┐
User Choices ────► │ Interaction FSM │
                   │    Python       │
                   └────────┬────────┘
                            │
                            ▼
                   ┌─────────────────┐
                   │      Furhat     │
                   │ Speech/Gesture  │
                   └────────┬────────┘
                            │
                            ▼
                         User
The perception subsystem provides uncertain affective information, while the Furhat interaction subsystem uses that information together with speech and user choices to provide a structured and socially adaptive pitch rehearsal.
 
Key Design Principle
The central design principle of the interaction subsystem is:
Adapt when the evidence is reliable, but always keep the user in control.
The FSM provides predictable dialogue behaviour, while affective cues add social adaptability without taking control away from the user.

<img width="468" height="658" alt="image" src="https://github.com/user-attachments/assets/f05c4b5e-b5da-4f50-b7b3-690808ec0f84" />
