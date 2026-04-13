import argparse
import socket

import mido
import sounddevice as sd

from core import VoiceToMidi, VoiceToMidiConfig, open_midi_output
from gui import MainWindow, create_app


class UdpMidiOut:
    def __init__(self, host: str = "127.0.0.1", port: int = 5006):
        self._addr = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass

    def send(self, msg: mido.Message) -> None:
        t = msg.type
        ch = int(getattr(msg, "channel", 0)) & 0x0F

        if t == "note_on":
            status = 0x90 | ch
            data = bytes([status, int(msg.note) & 0x7F, int(msg.velocity) & 0x7F])
        elif t == "note_off":
            status = 0x80 | ch
            data = bytes([status, int(msg.note) & 0x7F, int(msg.velocity) & 0x7F])
        elif t == "pitchwheel":
            status = 0xE0 | ch
            value = int(msg.pitch)
            value14 = max(0, min(16383, value + 8192))
            lsb = value14 & 0x7F
            msb = (value14 >> 7) & 0x7F
            data = bytes([status, lsb, msb])
        elif t == "control_change":
            status = 0xB0 | ch
            data = bytes([status, int(msg.control) & 0x7F, int(msg.value) & 0x7F])
        elif t == "program_change":
            status = 0xC0 | ch
            data = bytes([status, int(msg.program) & 0x7F, 0])
        elif t == "aftertouch":
            status = 0xD0 | ch
            data = bytes([status, int(msg.value) & 0x7F, 0])
        else:
            return

        try:
            self._sock.sendto(data, self._addr)
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--list-midi", action="store_true")
    ap.add_argument("--midi-out", default=None)
    ap.add_argument("--udp", action="store_true", help="Send MIDI to VST bridge via UDP (127.0.0.1:5006)")
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("--udp-port", type=int, default=5006)
    ap.add_argument("--wasapi-exclusive", action="store_true", help="Request WASAPI exclusive mode (Windows)")
    args = ap.parse_args()

    if args.list_midi:
        for n in mido.get_output_names():
            print(n)
        return 0

    cfg = VoiceToMidiConfig()
    defaults = VoiceToMidiConfig()

    if args.udp:
        midi_out = UdpMidiOut(host=args.udp_host, port=args.udp_port)
    elif args.midi_out:
        midi_out = mido.open_output(args.midi_out)
    else:
        midi_out = open_midi_output("VoiceToMIDI", virtual=True)

    engine = VoiceToMidi(cfg, midi_out=midi_out)

    extra_settings = None
    if args.wasapi_exclusive:
        wasapi_settings = getattr(sd, "WasapiSettings", None)
        if wasapi_settings is not None:
            try:
                extra_settings = wasapi_settings(exclusive=True)
            except Exception:
                extra_settings = None

    try:
        stream = sd.Stream(
            channels=1,
            samplerate=cfg.sample_rate,
            blocksize=cfg.blocksize,
            dtype="float32",
            latency="low",
            extra_settings=extra_settings,
            callback=engine.audio_callback,
        )
    except sd.PortAudioError as e:
        if args.wasapi_exclusive:
            print(f"WASAPI exclusive failed ({e}). Falling back to shared mode.")
            stream = sd.Stream(
                channels=1,
                samplerate=cfg.sample_rate,
                blocksize=cfg.blocksize,
                dtype="float32",
                latency="low",
                callback=engine.audio_callback,
            )
        else:
            raise

    app = create_app()
    window = MainWindow(cfg, defaults, engine, midi_out, stream)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
