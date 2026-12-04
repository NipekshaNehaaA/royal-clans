"""Preflight diagnostics (`python -m callout doctor`)."""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import importlib.util
from pathlib import Path
import re
from typing import Literal, Optional

from callout.arena.calibrate import (
    CalibrationData,
    DEFAULT_CALIBRATION_PATH,
    check_resolution_drift,
    check_window_drift,
    get_emulator_window_rect,
    load_calibration,
)
from callout.core.settings import Settings, load_settings


Status = Literal["PASS", "WARN", "FAIL"]

REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("sounddevice", "sounddevice"),
    ("vosk", "vosk"),
    ("faster-whisper", "faster_whisper"),
    ("rapidfuzz", "rapidfuzz"),
    ("mss", "mss"),
    ("onnxruntime", "onnxruntime"),
    ("PyQt6", "PyQt6"),
    ("torch", "torch"),
    ("opencv", "cv2"),
)

_PLACEHOLDER_CORNERS = [[90, 140], [630, 140], [630, 960], [90, 960]]
_PLACEHOLDER_SIZE = [720, 1280]

_OUTBOUND_PATTERN = re.compile(
    r"(https?://|requests\.(get|post|put|delete)|urllib\.request|httpx\.|http\.client|socket\.create_connection)",
    re.IGNORECASE,
)
_ALLOWED_DOWNLOADER_FILES = frozenset({"cache_models.py"})


@dataclass(slots=True)
class CheckResult:
    """Single preflight check outcome."""

    name: str
    status: Status
    detail: str


def is_placeholder_calibration(cal: CalibrationData) -> bool:
    """Return True if calibration matches the repo's default placeholder."""
    return (
        cal.arena_corners == _PLACEHOLDER_CORNERS
        and cal.screen_size == _PLACEHOLDER_SIZE
    )


def find_emulator_window(title_hint: str = "") -> Optional[tuple[str, tuple[int, int]]]:
    """Find a visible emulator window on Windows and return (title, (w, h))."""
    user32 = getattr(ctypes, "windll", None)
    if user32 is None:
        return None
    user32 = user32.user32

    hints = [title_hint.lower()] if title_hint else ["bluestacks", "ldplayer"]
    matches: list[tuple[str, tuple[int, int]]] = []

    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        low = title.lower()
        if any(h in low for h in hints if h):
            rect = RECT()
            if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                w = max(0, rect.right - rect.left)
                h = max(0, rect.bottom - rect.top)
                if w > 100 and h > 100:
                    matches.append((title, (w, h)))
        return True

    user32.EnumWindows(WNDENUMPROC(_callback), 0)
    return matches[0] if matches else None


def check_packages() -> list[CheckResult]:
    """Check that all required Python packages are importable."""
    results: list[CheckResult] = []
    for display_name, mod_name in REQUIRED_PACKAGES:
        found = importlib.util.find_spec(mod_name) is not None
        results.append(
            CheckResult(
                name=f"pkg:{display_name}",
                status="PASS" if found else "FAIL",
                detail="installed" if found else "not installed",
            )
        )
    return results


def check_vosk_model(model_dir: Path) -> CheckResult:
    """Verify the local Vosk model folder exists and loads."""
    if not model_dir.exists():
        return CheckResult("vosk_model", "FAIL", f"missing directory: {model_dir}")
    try:
        from vosk import Model, SetLogLevel  # type: ignore

        SetLogLevel(-1)
        Model(str(model_dir))
        return CheckResult("vosk_model", "PASS", f"loaded: {model_dir.name}")
    except Exception as exc:
        return CheckResult("vosk_model", "FAIL", f"failed to load: {exc}")


def check_calibration(
    cal_path: Path = DEFAULT_CALIBRATION_PATH,
    emulator_size: Optional[tuple[int, int]] = None,
    emulator_rect: Optional[list[int]] = None,
) -> CheckResult:
    """Check calibration.json exists, is not placeholder, and matches emulator size/pos."""
    if not cal_path.exists():
        return CheckResult("calibration", "FAIL", f"missing: {cal_path}")
    try:
        cal = load_calibration(cal_path)
    except Exception as exc:
        return CheckResult("calibration", "FAIL", f"invalid JSON: {exc}")

    if is_placeholder_calibration(cal):
        return CheckResult(
            "calibration",
            "FAIL",
            "placeholder calibration.json detected; run 'python -m callout calibrate'",
        )

    if emulator_rect is not None:
        win_drift = check_window_drift(cal, emulator_rect)
        if win_drift:
            return CheckResult("calibration", "FAIL", win_drift)
    if emulator_size is not None:
        drift = check_resolution_drift(cal, emulator_size)
        if drift:
            return CheckResult("calibration", "FAIL", drift)
    return CheckResult(
        "calibration",
        "PASS",
        f"calibrated at {cal.screen_size[0]}x{cal.screen_size[1]}",
    )


def check_models_and_templates(
    onnx_path: Path,
    templates_dir: Path,
    deck: list[str],
) -> list[CheckResult]:
    """Check card_cnn.onnx and per-card templates."""
    results: list[CheckResult] = []
    if onnx_path.exists():
        results.append(CheckResult("card_cnn.onnx", "PASS", f"present ({onnx_path.name})"))
    else:
        results.append(CheckResult("card_cnn.onnx", "WARN", f"missing: {onnx_path}"))

    missing: list[str] = []
    for card in deck:
        png = templates_dir / f"{card}.png"
        subdir = templates_dir / card
        has_sub = subdir.is_dir() and any(subdir.glob("*.png"))
        if not png.exists() and not has_sub:
            missing.append(card)
    if not missing:
        results.append(CheckResult("templates", "PASS", f"all {len(deck)} deck cards present"))
    else:
        status: Status = "WARN" if onnx_path.exists() else "FAIL"
        results.append(
            CheckResult("templates", status, f"missing {len(missing)}/{len(deck)}: {', '.join(missing[:4])}")
        )
    return results


def check_optional_caches() -> list[CheckResult]:
    """Check whether Whisper tiny.en and Silero VAD are cached locally (WARN only)."""
    results: list[CheckResult] = []
    # Whisper tiny.en cache check
    try:
        from faster_whisper import WhisperModel  # type: ignore

        WhisperModel("tiny.en", device="cpu", compute_type="int8", local_files_only=True)
        results.append(CheckResult("cache:whisper_tiny.en", "PASS", "cached locally"))
    except Exception:
        results.append(
            CheckResult("cache:whisper_tiny.en", "WARN", "not cached locally (optional)")
        )

    # Silero VAD cache check
    try:
        import torch

        hub_dir = Path(torch.hub.get_dir())
        silero_dirs = list(hub_dir.glob("*silero-vad*"))
        if silero_dirs:
            results.append(CheckResult("cache:silero_vad", "PASS", "cached locally"))
        else:
            results.append(
                CheckResult("cache:silero_vad", "WARN", "not cached locally (optional)")
            )
    except Exception:
        results.append(CheckResult("cache:silero_vad", "WARN", "torch hub unavailable (optional)"))

    return results


def check_microphone(sample_rate: int = 16000) -> CheckResult:
    """Check default input mic device and 16 kHz mono support."""
    try:
        import sounddevice as sd  # type: ignore

        dev = sd.query_devices(kind="input")
        sd.check_input_settings(samplerate=sample_rate, channels=1, dtype="int16")
        name = dev.get("name", "default") if isinstance(dev, dict) else str(dev)
        return CheckResult("microphone", "PASS", f"{name} @ {sample_rate} Hz")
    except Exception as exc:
        return CheckResult("microphone", "FAIL", f"mic unavailable: {exc}")


def check_network_off(source_root: Path) -> CheckResult:
    """Scan Python source under source_root for outbound network calls/URLs."""
    hits: list[str] = []
    for py_file in sorted(source_root.rglob("*.py")):
        if py_file.name in _ALLOWED_DOWNLOADER_FILES:
            continue
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if _OUTBOUND_PATTERN.search(line):
                hits.append(f"{py_file.name}:{line_no}")
    if hits:
        return CheckResult("network_off", "FAIL", f"outbound pattern in {', '.join(hits[:5])}")
    return CheckResult("network_off", "PASS", "0 outbound calls/URLs found")


def run_doctor(
    settings: Optional[Settings] = None,
    cal_path: Path = DEFAULT_CALIBRATION_PATH,
    pkg_root: Optional[Path] = None,
) -> list[CheckResult]:
    """Run all preflight checks and return ordered CheckResult list."""
    cfg = settings or load_settings()
    root = pkg_root or Path(__file__).resolve().parent.parent

    results: list[CheckResult] = []
    results.extend(check_packages())
    results.append(check_vosk_model(root / "models" / "vosk-model-small-en-us-0.15"))

    win_hint = ""
    if cal_path.exists():
        try:
            win_hint = load_calibration(cal_path).window_title
        except Exception:
            win_hint = ""
    emu = get_emulator_window_rect(win_hint)
    if emu is not None:
        emu_title, emu_rect = emu
        emu_size: Optional[tuple[int, int]] = (emu_rect[2], emu_rect[3])
        results.append(
            CheckResult("emulator_window", "PASS", f"{emu_title} ({emu_size[0]}x{emu_size[1]})")
        )
    else:
        emu_rect = None
        emu_size = None
        results.append(
            CheckResult("emulator_window", "WARN", "BlueStacks/LDPlayer window not detected")
        )

    results.append(
        check_calibration(cal_path=cal_path, emulator_size=emu_size, emulator_rect=emu_rect)
    )
    results.extend(
        check_models_and_templates(
            onnx_path=root / "models" / "card_cnn.onnx",
            templates_dir=root / "templates",
            deck=cfg.deck,
        )
    )
    results.extend(check_optional_caches())
    results.append(check_microphone())
    results.append(check_network_off(root))
    return results


def format_doctor_report(results: list[CheckResult]) -> str:
    """Format CheckResult list into an aligned console report."""
    lines = ["=== CallOut Preflight Doctor ==="]
    for r in results:
        lines.append(f"[{r.status:<4}] {r.name:<24} {r.detail}")
    fails = sum(1 for r in results if r.status == "FAIL")
    warns = sum(1 for r in results if r.status == "WARN")
    lines.append(f"Summary: {len(results)} checks | {fails} FAIL | {warns} WARN")
    return "\n".join(lines)
