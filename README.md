# GestureVoice — Smart Finger Gesture Speech Assistant

A real-time, camera-based communication assistant designed for non-speaking individuals. It translates finger gestures into spoken words using on-device AI hand tracking (MediaPipe HandLandmarker) and browser Text-to-Speech (Web Speech API).

## Features
- **13 Built-in Communication Gestures**: Covers core responses (*Yes*, *No*, *Thank You*, *Okay*), essential needs (*Water*, *Food*, *Restroom*, *Help*), feelings (*I'm Okay*, *Pain/Uncomfortable*, *I Love You*), and a **Two-Hand Emergency SOS**.
- **Smart Dwell-Time Activation**: Requires holding a gesture steady for a configurable duration (`0.3s`–`2.0s`) with a live circular progress ring and temporal smoothing to prevent accidental triggers.
- **Instant Speak & Sentence Builder Modes**: Speak phrases immediately or chain multiple gestures into a full sentence.
- **Customizable Phrases**: Click the ✏️ icon on any gesture card to personalize what it says (saved automatically in `localStorage`).
- **Accessible Fallback**: Every gesture card can also be tapped/clicked directly to speak.

## How to Run
Because browsers require a local server (or HTTPS) for ES modules and webcam access, start a local server in `d:\create`:

```powershell
python -m http.server 8080
```

Then open `http://localhost:8080` in Chrome or Edge and click **Start Camera**.
