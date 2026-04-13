use crossbeam_channel::{Receiver, Sender};
use nih_plug::prelude::*;
use std::net::UdpSocket;
use std::sync::Arc;
use std::thread;

const UDP_RECV_ADDR: &str = "127.0.0.1:5006";
const UDP_SEND_ADDR: &str = "127.0.0.1:5005";

const PKT_BASIC: u8 = 0x00;
const PKT_SYSEX: u8 = 0x01;

struct MidiPacket {
    timing: u32,
    data: Vec<u8>,
}

#[derive(Default, Params)]
struct VstBridgeParams {}

struct VstBridge {
    params: Arc<VstBridgeParams>,

    to_python: Sender<MidiPacket>,
    from_python: Receiver<MidiPacket>,
}

impl Default for VstBridge {
    fn default() -> Self {
        let (to_python_tx, to_python_rx) = crossbeam_channel::bounded::<MidiPacket>(2048);
        let (from_python_tx, from_python_rx) = crossbeam_channel::bounded::<MidiPacket>(2048);

        spawn_udp_bridge_threads(to_python_rx, from_python_tx);

        Self {
            params: Arc::new(VstBridgeParams::default()),
            to_python: to_python_tx,
            from_python: from_python_rx,
        }
    }
}

impl Plugin for VstBridge {
    const NAME: &'static str = "VST Bridge";
    const VENDOR: &'static str = "openvc";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";

    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    // MIDI effect, no audio I/O
    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[];

    const MIDI_INPUT: MidiConfig = MidiConfig::MidiCCs;
    const MIDI_OUTPUT: MidiConfig = MidiConfig::MidiCCs;
    const SAMPLE_ACCURATE_AUTOMATION: bool = true;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn process(
        &mut self,
        _buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        // Send incoming events to Python
        while let Some(event) = context.next_event() {
            let timing = event.timing();
            match event {
                NoteEvent::MidiCC {
                    channel,
                    cc,
                    value,
                    ..
                } => {
                    let status = 0xB0 | (channel & 0x0F);
                    let data2 = (value.clamp(0.0, 1.0) * 127.0).round() as u8;
                    let _ = self.to_python.try_send(MidiPacket {
                        timing,
                        data: vec![status as u8, cc, data2],
                    });
                }
                NoteEvent::MidiPitchBend { channel, value, .. } => {
                    let status = 0xE0 | (channel & 0x0F);
                    let v = (value.clamp(0.0, 1.0) * 16383.0).round() as u16;
                    let lsb = (v & 0x7F) as u8;
                    let msb = ((v >> 7) & 0x7F) as u8;
                    let _ = self.to_python.try_send(MidiPacket {
                        timing,
                        data: vec![status as u8, lsb, msb],
                    });
                }
                NoteEvent::NoteOn {
                    channel,
                    note,
                    velocity,
                    ..
                } => {
                    let status = 0x90 | (channel & 0x0F);
                    let vel = (velocity.clamp(0.0, 1.0) * 127.0).round() as u8;
                    let _ = self.to_python.try_send(MidiPacket {
                        timing,
                        data: vec![status as u8, note, vel],
                    });
                }
                NoteEvent::NoteOff {
                    channel,
                    note,
                    velocity,
                    ..
                } => {
                    let status = 0x80 | (channel & 0x0F);
                    let vel = (velocity.clamp(0.0, 1.0) * 127.0).round() as u8;
                    let _ = self.to_python.try_send(MidiPacket {
                        timing,
                        data: vec![status as u8, note, vel],
                    });
                }
                NoteEvent::MidiChannelPressure {
                    channel,
                    pressure,
                    ..
                } => {
                    let status = 0xD0 | (channel & 0x0F);
                    let p = (pressure.clamp(0.0, 1.0) * 127.0).round() as u8;
                    let _ = self.to_python.try_send(MidiPacket {
                        timing,
                        data: vec![status as u8, p],
                    });
                }
                NoteEvent::MidiSysEx { .. } => {
                    // Not currently forwarded to Python from the host.
                }
                _ => {}
            }
        }

        // Emit MIDI from Python back to host
        while let Ok(pkt) = self.from_python.try_recv() {
            if let Ok(event) = NoteEvent::<()>::from_midi(pkt.timing, &pkt.data) {
                let _ = context.send_event(event);
            }
        }

        ProcessStatus::Normal
    }
}

impl ClapPlugin for VstBridge {
    const CLAP_ID: &'static str = "com.openvc.vstbridge";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("UDP MIDI bridge between a host and a Python app");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[ClapFeature::NoteEffect, ClapFeature::Utility];
}

impl Vst3Plugin for VstBridge {
    const VST3_CLASS_ID: [u8; 16] = *b"OpenVCVstBridge0";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] =
        &[Vst3SubCategory::Fx, Vst3SubCategory::Tools];
}

nih_export_clap!(VstBridge);
nih_export_vst3!(VstBridge);

fn spawn_udp_bridge_threads(to_python_rx: Receiver<MidiPacket>, from_python_tx: Sender<MidiPacket>) {
    // Plugin -> Python (non-realtime thread)
    thread::spawn(move || {
        let sock = match UdpSocket::bind("127.0.0.1:0") {
            Ok(s) => s,
            Err(_) => return,
        };
        let _ = sock.connect(UDP_SEND_ADDR);

        while let Ok(pkt) = to_python_rx.recv() {
            let bytes = encode_packet(&pkt);
            let _ = sock.send(&bytes);
        }
    });

    // Python -> Plugin (non-realtime thread)
    thread::spawn(move || {
        let sock = match UdpSocket::bind(UDP_RECV_ADDR) {
            Ok(s) => s,
            Err(_) => return,
        };
        let mut buf = [0u8; 2048];
        loop {
            match sock.recv(&mut buf) {
                Ok(n) => {
                    if let Some(pkt) = decode_packet(&buf[..n]) {
                        let _ = from_python_tx.try_send(pkt);
                    }
                }
                Err(_) => break,
            }
        }
    });
}

fn encode_packet(pkt: &MidiPacket) -> Vec<u8> {
    // Basic framing:
    // - BASIC: [0x00, timing_u16_le, status, d1, d2]
    // - SYSEX: [0x01, timing_u16_le, len_u16_le, payload...]
    let timing16 = (pkt.timing.min(u16::MAX as u32)) as u16;
    if pkt.data.first().copied() == Some(0xF0) {
        let len16 = (pkt.data.len().min(u16::MAX as usize)) as u16;
        let mut out = Vec::with_capacity(1 + 2 + 2 + pkt.data.len());
        out.push(PKT_SYSEX);
        out.extend_from_slice(&timing16.to_le_bytes());
        out.extend_from_slice(&len16.to_le_bytes());
        out.extend_from_slice(&pkt.data[..len16 as usize]);
        out
    } else {
        let mut out = Vec::with_capacity(1 + 2 + 3);
        out.push(PKT_BASIC);
        out.extend_from_slice(&timing16.to_le_bytes());
        out.push(*pkt.data.get(0).unwrap_or(&0));
        out.push(*pkt.data.get(1).unwrap_or(&0));
        out.push(*pkt.data.get(2).unwrap_or(&0));
        out
    }
}

fn decode_packet(bytes: &[u8]) -> Option<MidiPacket> {
    // Backward compat: raw 3-byte MIDI => timing=0
    if bytes.len() == 3 {
        return Some(MidiPacket {
            timing: 0,
            data: bytes.to_vec(),
        });
    }

    if bytes.len() < 4 {
        return None;
    }

    let kind = bytes[0];
    let timing = u16::from_le_bytes([bytes[1], bytes[2]]) as u32;

    match kind {
        PKT_BASIC => {
            if bytes.len() < 6 {
                return None;
            }
            Some(MidiPacket {
                timing,
                data: vec![bytes[3], bytes[4], bytes[5]],
            })
        }
        PKT_SYSEX => {
            if bytes.len() < 6 {
                return None;
            }
            let len = u16::from_le_bytes([bytes[3], bytes[4]]) as usize;
            if bytes.len() < 5 + len {
                return None;
            }
            let payload = bytes[5..5 + len].to_vec();
            Some(MidiPacket { timing, data: payload })
        }
        _ => None,
    }
}
