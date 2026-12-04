# CallOut

A local, real-time, voice-controlled arena card-game player-assist system.
Players speak natural callouts (e.g., *"Valkyrie center, then Fireball right bridge"*),
and CallOut recognizes speech locally on-device, tracks hand slots and elixir, and taps
the target arena coordinates in a live match.

Human-in-the-loop controller: it executes the player's intent and does **not** decide
strategy on its own.

> **Disclaimer:** This project is **not affiliated with Supercell**. It does not use any
> official Supercell APIs or assets.
>
> **Responsible Use:** Intended strictly for educational/hackathon experimentation on a
> throwaway account in **Training Camp** or **Friendly Battle** only.

## Architecture

- **Audio & Input** (`callout/audio/`, `callout/input/`): `sounddevice` 16 kHz mic stream,
  Silero/RMS VAD, restricted-grammar Vosk streaming STT with `faster-whisper tiny.en`
  local fallback, F9 push-to-talk, and typed command fallback.
- **NLU** (`callout/nlp/`): text normalizer, `aliases.json` (with voice-added `"call <card> <alias>"`),
  rule-based parser + `rapidfuzz` fuzzy matching, chained plays, relative callouts, and elixir conditions.
- **Decision** (`callout/core/`): `EventBus` (non-blocking pub/sub queues), `ElixirModel`
  (regen clock fused with vision), `PlayQueue`, `VetoWindow`, `Planner` state machine, and `LatencyTracker`.
- **Vision & Training** (`callout/vision/`, `callout/training/`): `mss` capture, HSV elixir bar
  reader, ONNX `CardCNN` hand classifier with `cv2.matchTemplate` fallback, and 8-card `CycleTracker`.
- **Arena & Control** (`callout/arena/`, `callout/control/`): 4-corner OpenCV homography,
  18×32 tile grid with troop/spell legality clamping, and switchable `pc_emulator` / `scrcpy` executors.
- **HUD & Telemetry** (`callout/ui/`, `callout/data/`, `tools/`): frameless always-on-top PyQt6 HUD
  and SQLite match/latency logger with `tools/latency_report.py`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place an offline Vosk English model (e.g. `vosk-model-small-en-us-0.15`) under
`callout/models/vosk-model-small-en-us-0.15` for live voice recognition.

## Demo Script

1. **Calibrate** your emulator window once:
   ```powershell
   python -m callout calibrate
   ```
2. **Verify tapping** a zone (dry-run, then live):
   ```powershell
   python -m callout tap center --dry-run
   python -m callout tap center
   ```
3. **Collect & train card classifier** (optional if using template matching):
   ```powershell
   python -m callout.training.collect_slots --out training_data
   python -m callout.training.train_card_cnn --data training_data --epochs 15
   python -m callout.training.export_onnx
   ```
4. **Launch CallOut** (HUD + Vision + Audio + Planner):
   ```powershell
   python -m callout run --dry-run
   ```
   *(Remove `--dry-run` for live taps; add `--ptt` to gate mic with `F9`.)*
5. **View post-match latency report & histogram:**
   ```powershell
   python -m tools.latency_report --db callout_data.db
   ```

## Testing

```powershell
python -m pytest -v
```
