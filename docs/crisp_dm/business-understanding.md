# Business Understanding

The project turns ordinary webcam input into hands-free commands for a React
demo and supported Chrome pages. A user can scroll a page or navigate a link
while their hands are occupied or when a mouse or keyboard is inconvenient.
Real-time feedback lets the user see whether a pose was recognized and correct
it before continuing. The React demo maps six gesture classes to card actions
using a Random Forest. The Chrome extension counts extended fingers from
MediaPipe landmarks to control scrolling and navigation. Each workflow needs
its own evaluation. [Project overview](../../README.md)

| Workflow | Success criteria | Evidence available |
| --- | --- | --- |
| Six-class classifier | Measure macro F1, accuracy, and per-class recall on held-out subjects. Report how many images the deployed confidence threshold labels correctly or returns as unknown. | The reference test run reports 100% accuracy and macro F1 on 79 retained still images. At the API's 0.70 confidence threshold, 76 were labeled correctly and three returned unknown. |
| Live React demo | Confirm that each of the six stable poses triggers its mapped card action. Record correct actions, missed actions, unintended actions, and time from pose to action. | The webcam checklist defines the manual steps. Results from physical-webcam testing are pending. |
| Live Chrome controls | Sustain scrolling for ten seconds in each direction, switch directions, and stop on a fist. Confirm that highlighting, opening a link, and Back each fire once per deliberate pose. Record time to action and unintended commands while varying hand, camera angle, and lighting. | Automated tests and still-image replay cover scrolling and transitions. Physical-webcam validation is pending. |

Sources: [Reference test metrics](../../artifacts/metrics/test/model_metrics.json),
[React webcam checklist](../../frontend/README.md), and
[Chrome replay and webcam checklist](../../browser-extension/README.md).
