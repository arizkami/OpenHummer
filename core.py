import math
import queue
import sys
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Tuple

import mido
import noisereduce as nr
import numpy as np
import sounddevice as sd

from pitchdetection import (
    autocorr_pitch,
    cents_deviation,
    KEY_NAMES,
    OnsetDetector,
    quantize_to_scale,
    SCALES,
    VowelDetector,
)


def freq_to_midi_note(freq_hz: float) -> int:
    if freq_hz <= 0:
        return 0
    return int(round(69 + 12 * math.log2(freq_hz / 440.0)))


def midi_note_to_name(note: int) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    octave = (note // 12) - 1
    return f"{names[note % 12]}{octave}"


def clamp_int(x: float, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, int(x))))


def rms_dbfs(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    r = float(np.sqrt(np.mean(x * x)) + 1e-12)
    return 20.0 * math.log10(r)


@dataclass
class VoiceToMidiConfig:
    sample_rate: int = 44100
    blocksize: int = 256
    analysis_window: int = 1024
    fmin: float = 80.0
    fmax: float = 2000.0
    gate_db: float = -45.0
    clarity_threshold: float = 0.35
    note_stability_frames: int = 1
    note_off_silence_ms: int = 30
    note_change_hysteresis_cents: float = 120.0
    min_note_change_ms: int = 30
    note_transition_ms: int = 0
    perfect_pitch_window_cents: float = 50.0
    attack_ms: int = 20
    output_octave_shift: int = 0
    midi_channel: int = 0
    noise_reduction: bool = False
    pitch_smooth: float = 0.2
    scale_key: int = 0
    scale_name: str = "Chromatic"
    pitch_bend_range: int = 2
    pitch_bend: bool = True
    legato: bool = True
    onset_detection: bool = True
    onset_threshold: float = 0.15
    onset_cooldown_ms: int = 120


class NoteState(Enum):
    IDLE = auto()
    ATTACK = auto()
    HOLD = auto()
    RELEASE = auto()


class VoiceToMidi:
    def __init__(self, cfg: VoiceToMidiConfig, midi_out: mido.ports.BaseOutput):
        self.cfg = cfg
        self.midi_out = midi_out

        self.pitch_shift_semitones = 0

        self.audio_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=64)
        self.ring = np.zeros(cfg.analysis_window, dtype=np.float32)
        self.ring_fill = 0

        self.active_note: Optional[int] = None
        self.last_voiced_time = 0.0

        self._state: NoteState = NoteState.IDLE
        self._attack_start_time: float = 0.0
        self._release_start_time: float = 0.0
        self._attack_candidate_note: Optional[int] = None
        self._attack_candidate_velocity: int = 0

        self._stable_note: Optional[int] = None
        self._stable_count = 0

        self.last_pitch_hz: Optional[float] = None
        self.last_db = -120.0
        self.last_clarity = 0.0
        self.last_velocity: int = 0
        self._pitch_ema: Optional[float] = None
        self.monitoring: bool = False
        self.last_pitch_bend: int = 0
        self._last_note_change_time = 0.0
        self._exact_midi_hist = deque(maxlen=5)
        self._last_onset_time = 0.0
        self._glide_active: bool = False
        self._glide_from_note: int = 0
        self._glide_to_note: int = 0
        self._glide_velocity: int = 0
        self._glide_start_time: float = 0.0
        self._glide_duration_s: float = 0.0
        self._onset_det = OnsetDetector()
        self.last_onset: bool = False
        self._vowel_det = VowelDetector()
        self.last_vowel: dict = {"AAA": 0.0, "EEE": 0.0, "OOO": 0.0}

    def audio_callback(self, indata, outdata, frames, time_info, status):
        if status:
            pass
        x = indata[:, 0].copy()
        try:
            self.audio_q.put_nowait(x)
        except queue.Full:
            pass
        if self.monitoring:
            outdata[:] = indata
        else:
            outdata.fill(0)

    def _push_ring(self, x: np.ndarray) -> None:
        x = x.astype(np.float32, copy=False)
        n = len(x)
        if n >= len(self.ring):
            self.ring[:] = x[-len(self.ring) :]
            self.ring_fill = len(self.ring)
            return

        if self.ring_fill < len(self.ring):
            needed = min(n, len(self.ring) - self.ring_fill)
            self.ring[self.ring_fill : self.ring_fill + needed] = x[:needed]
            self.ring_fill += needed
            if needed < n:
                self.ring[:- (n - needed)] = self.ring[(n - needed) :]
                self.ring[-(n - needed) :] = x[needed:]
        else:
            self.ring[:-n] = self.ring[n:]
            self.ring[-n:] = x

    def _send_note_on(self, note: int, velocity: int) -> None:
        self.last_velocity = velocity
        self.midi_out.send(
            mido.Message(
                "note_on",
                note=note,
                velocity=velocity,
                channel=self.cfg.midi_channel,
            )
        )

    def _send_note_off(self, note: int) -> None:
        self.last_velocity = 0
        self.midi_out.send(
            mido.Message(
                "note_off",
                note=note,
                velocity=0,
                channel=self.cfg.midi_channel,
            )
        )

    def _update_pitch_bend(self) -> None:
        if not self.cfg.pitch_bend or self.active_note is None or self._pitch_ema is None:
            return
        target_hz = 440.0 * 2.0 ** ((self.active_note - 69) / 12.0)
        cents = 1200.0 * math.log2(self._pitch_ema / target_hz) if target_hz > 0 else 0.0
        max_cents = self.cfg.pitch_bend_range * 100.0
        pb = int(max(-8191, min(8191, cents / max_cents * 8191)))
        if pb != self.last_pitch_bend:
            self.last_pitch_bend = pb
            self.midi_out.send(
                mido.Message("pitchwheel", pitch=pb, channel=self.cfg.midi_channel)
            )

    def _send_pitch_bend(self, pb: int) -> None:
        pb = int(max(-8191, min(8191, pb)))
        if pb != self.last_pitch_bend:
            self.last_pitch_bend = pb
            self.midi_out.send(
                mido.Message("pitchwheel", pitch=pb, channel=self.cfg.midi_channel)
            )

    def _cancel_glide(self) -> None:
        self._glide_active = False
        self._glide_duration_s = 0.0

    def _start_glide(self, to_note: int, velocity: int, now: float) -> bool:
        if (
            self.cfg.note_transition_ms <= 0
            or self.active_note is None
            or to_note == self.active_note
            or not self.cfg.pitch_bend
            or not self.cfg.legato
        ):
            return False

        delta = int(to_note) - int(self.active_note)
        if abs(delta) > int(self.cfg.pitch_bend_range):
            return False

        self._glide_active = True
        self._glide_from_note = int(self.active_note)
        self._glide_to_note = int(to_note)
        self._glide_velocity = int(velocity)
        self._glide_start_time = float(now)
        self._glide_duration_s = float(self.cfg.note_transition_ms) / 1000.0
        return True

    def _update_glide(self, now: float) -> None:
        if not self._glide_active or self.active_note is None:
            return

        dur = float(self._glide_duration_s)
        if dur <= 1e-9:
            self._glide_active = False
            return

        t = (float(now) - float(self._glide_start_time)) / dur
        if t >= 1.0:
            to_note = int(self._glide_to_note)
            from_note = int(self._glide_from_note)
            vel = int(self._glide_velocity)
            self._glide_active = False
            self._send_pitch_bend(0)
            self._send_note_on(to_note, vel)
            self._send_note_off(from_note)
            self.active_note = to_note
            self._last_note_change_time = float(now)
            return

        delta_semitones = float(self._glide_to_note - self._glide_from_note)
        cents = delta_semitones * 100.0 * max(0.0, min(1.0, t))
        max_cents = float(self.cfg.pitch_bend_range) * 100.0
        pb = int(max(-8191.0, min(8191.0, cents / max_cents * 8191.0)))
        self._send_pitch_bend(pb)

    def _set_active_note(self, note: Optional[int], velocity: int, now: float) -> None:
        if note == self.active_note:
            return

        if self.cfg.legato and note is not None and self.active_note is not None:
            self._send_note_on(note, velocity)
            self._send_note_off(self.active_note)
            self.active_note = note
            self._last_note_change_time = now
        else:
            if self.active_note is not None:
                if self.last_pitch_bend != 0:
                    self.last_pitch_bend = 0
                    self.midi_out.send(
                        mido.Message("pitchwheel", pitch=0, channel=self.cfg.midi_channel)
                    )
                self._send_note_off(self.active_note)
            self.active_note = note
            if note is not None:
                self._send_note_on(note, velocity)
            self._last_note_change_time = now

    def process_once(self) -> None:
        updated = False
        blocks = []
        while True:
            try:
                blocks.append(self.audio_q.get_nowait())
            except queue.Empty:
                break

        if blocks:
            # If the GUI/update loop stalls even briefly, the queue can build up. Processing all
            # queued blocks increases latency. Instead, keep only the newest few blocks.
            keep = 4
            for x in blocks[-keep:]:
                self._push_ring(x)
            updated = True

        if not updated or self.ring_fill < len(self.ring):
            return

        db = rms_dbfs(self.ring)
        self.last_db = db

        now = time.monotonic()

        if self._glide_active:
            self._update_glide(now)

        voiced = db >= self.cfg.gate_db

        if self.cfg.onset_detection:
            onset = self._onset_det.process(
                self.ring, db,
                flux_threshold=self.cfg.onset_threshold,
            )
            if onset and (now - float(self._last_onset_time)) * 1000.0 >= float(
                self.cfg.onset_cooldown_ms
            ):
                self._last_onset_time = float(now)
                self.last_onset = True
                self._stable_note = None
                self._stable_count = max(0, self.cfg.note_stability_frames - 1)
            else:
                self.last_onset = False
        else:
            self.last_onset = False

        self.last_vowel = self._vowel_det.process(self.ring, self.cfg.sample_rate)

        if self.cfg.noise_reduction:
            pitch_audio = nr.reduce_noise(
                y=self.ring,
                sr=self.cfg.sample_rate,
                stationary=True,
                prop_decrease=0.6,
            ).astype(np.float32)
        else:
            pitch_audio = self.ring

        freq, clarity = autocorr_pitch(
            pitch_audio,
            sample_rate=self.cfg.sample_rate,
            fmin=self.cfg.fmin,
            fmax=self.cfg.fmax,
        )
        self.last_pitch_hz = freq
        self.last_clarity = clarity

        if freq is None or clarity < self.cfg.clarity_threshold:
            # If we can't confidently detect pitch, treat this as unvoiced for the state machine.
            voiced = False
        else:
            self.last_voiced_time = now

        # If unvoiced, manage release/idle behavior and stop doing pitch work
        if not voiced:
            if self._state in (NoteState.HOLD, NoteState.ATTACK):
                if self._state != NoteState.RELEASE:
                    self._state = NoteState.RELEASE
                    self._release_start_time = float(now)

            if self._state == NoteState.RELEASE:
                if (now - float(self._release_start_time)) * 1000.0 >= float(
                    self.cfg.note_off_silence_ms
                ):
                    self._cancel_glide()
                    self._set_active_note(None, 0, now)
                    self._state = NoteState.IDLE
                    self._attack_candidate_note = None
                    self._stable_note = None
                    self._stable_count = 0
                    self._pitch_ema = None
                    self._onset_det.reset()
                    self._vowel_det.reset()
                    self.last_onset = False
            return

        # Voiced + confident pitch path
        alpha = self.cfg.pitch_smooth
        self._pitch_ema = freq if self._pitch_ema is None else alpha * freq + (1.0 - alpha) * self._pitch_ema

        exact = 69.0 + 12.0 * math.log2(self._pitch_ema / 440.0) if self._pitch_ema > 0 else 0.0
        exact += float(self.pitch_shift_semitones)
        exact += float(self.cfg.output_octave_shift) * 12.0

        self._exact_midi_hist.append(float(exact))
        if len(self._exact_midi_hist) >= 3:
            exact = float(sorted(self._exact_midi_hist)[len(self._exact_midi_hist) // 2])

        nearest = int(round(exact))
        dev_cents = (float(exact) - float(nearest)) * 100.0

        # Dynamic hysteresis to reduce jitter without blocking onsets
        hyst_cents = float(self.cfg.note_change_hysteresis_cents)
        if self.last_onset:
            hyst_cents = min(hyst_cents, 20.0)
        elif self.active_note is not None:
            age_ms = (now - float(self._last_note_change_time)) * 1000.0
            ramp = max(0.0, min(1.0, age_ms / 200.0))
            hyst_cents = 20.0 + (hyst_cents - 20.0) * ramp
            hyst_cents += (1.0 - float(clarity)) * 30.0
            hyst_cents = max(10.0, min(150.0, hyst_cents))

        if abs(dev_cents) <= float(self.cfg.perfect_pitch_window_cents):
            note = int(nearest)
        else:
            hyst = hyst_cents / 100.0
            if self.active_note is not None and abs(exact - float(self.active_note)) < (0.5 + hyst):
                note = int(self.active_note)
            else:
                note = int(nearest)

        note = clamp_int(note, 0, 127)
        note = quantize_to_scale(note, self.cfg.scale_key, SCALES[self.cfg.scale_name])

        # Stability filter to avoid jitter: require N consecutive frames of same note
        if self._stable_note == note:
            self._stable_count += 1
        else:
            self._stable_note = note
            self._stable_count = 1

        # Velocity from level, rough mapping
        vel = (db - self.cfg.gate_db) / (0.0 - self.cfg.gate_db)
        vel = clamp_int(vel * 110 + 10, 1, 127)

        # State transitions
        if self._state == NoteState.IDLE:
            self._state = NoteState.ATTACK
            self._attack_start_time = float(now)
            self._attack_candidate_note = None
            self._attack_candidate_velocity = 0

        if self._state == NoteState.ATTACK:
            if self._stable_count >= int(self.cfg.note_stability_frames):
                self._attack_candidate_note = int(note)
                self._attack_candidate_velocity = int(vel)

            if (now - float(self._attack_start_time)) * 1000.0 >= float(self.cfg.attack_ms):
                if self._attack_candidate_note is not None:
                    self._set_active_note(
                        int(self._attack_candidate_note),
                        int(self._attack_candidate_velocity),
                        now,
                    )
                    self._state = NoteState.HOLD
                else:
                    # If attack time elapsed but no stable note yet, extend attack
                    self._attack_start_time = float(now)
            self._update_pitch_bend()
            return

        if self._state == NoteState.RELEASE:
            # Re-voiced during release -> re-attack for clean retrigger
            self._state = NoteState.ATTACK
            self._attack_start_time = float(now)
            self._attack_candidate_note = None
            self._attack_candidate_velocity = 0
            self._update_pitch_bend()
            return

        # HOLD state: allow note changes with debounce/glide
        if self._state == NoteState.HOLD:
            if (
                self.active_note is not None
                and note != self.active_note
                and abs(int(note) - int(self.active_note)) <= 1
                and (now - self._last_note_change_time) * 1000.0 < float(self.cfg.min_note_change_ms)
                and not self.last_onset
            ):
                self._update_pitch_bend()
                return

            if self._start_glide(note, vel, now):
                return

            self._set_active_note(note, vel, now)
            self._update_pitch_bend()


def apply_note_shift(note: int, semitones: int) -> int:
    return clamp_int(note + semitones, 0, 127)



def open_midi_output(preferred_name: str = "VoiceToMIDI", virtual: bool = True) -> mido.ports.BaseOutput:
    try:
        return mido.open_output(preferred_name, virtual=virtual)
    except NotImplementedError:
        if sys.platform.startswith("win") and virtual:
            print(
                "Virtual MIDI ports are not supported by the Windows MultiMedia API. "
                "Falling back to a non-virtual MIDI output. "
                "If you need a virtual MIDI port, install a loopback driver (e.g. loopMIDI) and select it.",
                file=sys.stderr,
            )
            try:
                return mido.open_output(preferred_name, virtual=False)
            except OSError:
                names = mido.get_output_names()
                if not names:
                    raise RuntimeError(
                        "No MIDI output ports found. Install a MIDI driver/device (e.g. loopMIDI) "
                        "and try again."
                    )
                return mido.open_output(names[0])
        raise
    except TypeError:
        # Some backends don't support virtual kwarg
        return mido.open_output(preferred_name)
