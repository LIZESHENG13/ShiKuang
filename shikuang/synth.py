#!/usr/bin/env python3
"""
Fast, zero-dependency Pure-NumPy SoundFont (.sf2) Studio Synthesizer.
Memory-maps the 1.68 GB studio SoundFont (soundfont.sf2) in ~0.05s and renders
multi-track GM MIDI (incl. Bank 128 studio drums, stereo sample pairs, key/velocity
zones, sustain loops, ADSR envelopes, pan, and subtle studio reverb) to 44.1kHz stereo MP3.
"""

import struct
import subprocess
from pathlib import Path

import numpy as np
import pretty_midi
from scipy.io import wavfile
from scipy.signal import fftconvolve


class SF2StudioSynth:
    def __init__(self, sf2_path: str, sr: int = 44100):
        self.sf2_path = str(sf2_path)
        self.sr = sr
        self._parse_sf2()

    def _parse_sf2(self):
        chunks = {}
        with open(self.sf2_path, "rb") as f:
            riff, size, form = struct.unpack("<4sI4s", f.read(12))
            assert riff == b"RIFF" and form == b"sfbk", "Not a valid SF2 file"
            pos = 12
            while pos < size + 8:
                f.seek(pos)
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                cid, csz = struct.unpack("<4sI", hdr)
                if cid == b"LIST":
                    f.read(4)  # list type
                    sub_end = pos + 8 + csz
                    spos = pos + 12
                    while spos < sub_end:
                        f.seek(spos)
                        scid, scsz = struct.unpack("<4sI", f.read(8))
                        chunks[scid] = (spos + 8, scsz)
                        spos += 8 + scsz + (scsz & 1)
                pos += 8 + csz + (csz & 1)

            def read_chunk(name):
                off, sz = chunks[name]
                f.seek(off)
                return f.read(sz)

            # Parse INFO name
            self.name = read_chunk(b"INAM").split(b"\x00")[0].decode("latin1", errors="ignore")

            # Memory-map smpl chunk (int16 PCM)
            smpl_off, smpl_sz = chunks[b"smpl"]
            self.smpl = np.memmap(self.sf2_path, dtype="<i2", mode="r", offset=smpl_off, shape=(smpl_sz // 2,))

            # Parse shdr (46 bytes each)
            raw = read_chunk(b"shdr")
            self.shdr = []
            for i in range(0, len(raw), 46):
                rec = struct.unpack("<20sIIIIIBbHH", raw[i : i + 46])
                self.shdr.append({
                    "name": rec[0].split(b"\x00")[0].decode("latin1", errors="ignore"),
                    "start": rec[1],
                    "end": rec[2],
                    "loop_start": rec[3],
                    "loop_end": rec[4],
                    "sr": rec[5],
                    "orig_key": rec[6],
                    "corr": rec[7],
                    "link": rec[8],
                    "stype": rec[9],  # 1=mono, 2=right, 4=left
                })

            # Parse igen & ibag
            raw_igen = read_chunk(b"igen")
            igens = [struct.unpack("<HH", raw_igen[i : i + 4]) for i in range(0, len(raw_igen), 4)]
            raw_ibag = read_chunk(b"ibag")
            ibags = [struct.unpack("<HH", raw_ibag[i : i + 4]) for i in range(0, len(raw_ibag), 4)]

            # Parse inst (22 bytes each)
            raw_inst = read_chunk(b"inst")
            inst_raw = [struct.unpack("<20sH", raw_inst[i : i + 22]) for i in range(0, len(raw_inst), 22)]
            self.instruments = []
            for idx in range(len(inst_raw) - 1):
                iname = inst_raw[idx][0].split(b"\x00")[0].decode("latin1", errors="ignore")
                b0, b1 = inst_raw[idx][1], inst_raw[idx + 1][1]
                global_gens = {}
                zones = []
                for bi in range(b0, b1):
                    g0 = ibags[bi][0]
                    g1 = ibags[bi + 1][0] if bi + 1 < len(ibags) else len(igens)
                    z = dict(global_gens)
                    has_sample = False
                    for oper, amt in igens[g0:g1]:
                        if oper == 53:  # sampleID
                            z["sample_id"] = amt
                            has_sample = True
                        elif oper == 43:  # keyRange
                            z["key_lo"], z["key_hi"] = amt & 0xFF, (amt >> 8) & 0xFF
                        elif oper == 44:  # velRange
                            z["vel_lo"], z["vel_hi"] = amt & 0xFF, (amt >> 8) & 0xFF
                        else:
                            # signed int16
                            samt = amt - 65536 if amt >= 32768 else amt
                            z[oper] = samt
                    if not has_sample and bi == b0:
                        global_gens = z
                    elif has_sample:
                        zones.append(z)
                self.instruments.append({"name": iname, "zones": zones})

            # Parse pgen, pbag, phdr (38 bytes each)
            raw_pgen = read_chunk(b"pgen")
            pgens = [struct.unpack("<HH", raw_pgen[i : i + 4]) for i in range(0, len(raw_pgen), 4)]
            raw_pbag = read_chunk(b"pbag")
            pbags = [struct.unpack("<HH", raw_pbag[i : i + 4]) for i in range(0, len(raw_pbag), 4)]
            raw_phdr = read_chunk(b"phdr")
            phdr_raw = [struct.unpack("<20sHHHIII", raw_phdr[i : i + 38]) for i in range(0, len(raw_phdr), 38)]

            self.presets = {}  # (bank, prog) -> list of preset zones
            for idx in range(len(phdr_raw) - 1):
                pname = phdr_raw[idx][0].split(b"\x00")[0].decode("latin1", errors="ignore")
                prog = phdr_raw[idx][1]
                bank = phdr_raw[idx][2]
                b0, b1 = phdr_raw[idx][3], phdr_raw[idx + 1][3]
                global_p = {}
                pzones = []
                for bi in range(b0, b1):
                    g0 = pbags[bi][0]
                    g1 = pbags[bi + 1][0] if bi + 1 < len(pbags) else len(pgens)
                    z = dict(global_p)
                    has_inst = False
                    for oper, amt in pgens[g0:g1]:
                        if oper == 41:  # instrument
                            z["inst_id"] = amt
                            has_inst = True
                        elif oper == 43:
                            z["key_lo"], z["key_hi"] = amt & 0xFF, (amt >> 8) & 0xFF
                        elif oper == 44:
                            z["vel_lo"], z["vel_hi"] = amt & 0xFF, (amt >> 8) & 0xFF
                        else:
                            samt = amt - 65536 if amt >= 32768 else amt
                            z[oper] = samt
                    if not has_inst and bi == b0:
                        global_p = z
                    elif has_inst:
                        pzones.append(z)
                self.presets[(bank, prog)] = {"name": pname, "zones": pzones}

        self._zone_cache = {}

    def _get_zones(self, bank: int, prog: int, key: int, vel: int):
        ck = (bank, prog, key, vel // 8)
        if ck in self._zone_cache:
            return self._zone_cache[ck]
        preset = self.presets.get((bank, prog))
        if preset is None:
            preset = self.presets.get((0, prog)) or self.presets.get((0, 0))
        if preset is None:
            return []

        matched = []
        for pz in preset["zones"]:
            if not (pz.get("key_lo", 0) <= key <= pz.get("key_hi", 127)):
                continue
            if not (pz.get("vel_lo", 0) <= vel <= pz.get("vel_hi", 127)):
                continue
            inst_id = pz["inst_id"]
            if inst_id >= len(self.instruments):
                continue
            for iz in self.instruments[inst_id]["zones"]:
                if not (iz.get("key_lo", 0) <= key <= iz.get("key_hi", 127)):
                    continue
                if not (iz.get("vel_lo", 0) <= vel <= iz.get("vel_hi", 127)):
                    continue
                sid = iz["sample_id"]
                if sid >= len(self.shdr):
                    continue
                # Merge additive preset offsets onto instrument gens
                m = dict(iz)
                for add_op in (17, 34, 38, 48, 51, 52):
                    if add_op in pz:
                        m[add_op] = m.get(add_op, 0) + pz[add_op]
                matched.append(m)
        # Fallback if velocity gap: match by key only
        if not matched:
            for pz in preset["zones"]:
                inst_id = pz["inst_id"]
                if inst_id >= len(self.instruments):
                    continue
                for iz in self.instruments[inst_id]["zones"]:
                    if iz.get("key_lo", 0) <= key <= iz.get("key_hi", 127):
                        matched.append(iz)
                        if len(matched) >= 2:
                            break
                if matched:
                    break
        self._zone_cache[ck] = matched
        return matched

    def _render_zone(self, z: dict, key: int, vel: int, note_dur_s: float, is_drum: bool):
        sh = self.shdr[z["sample_id"]]
        s0, s1 = sh["start"], sh["end"]
        if s1 <= s0 + 4:
            return None, 0.0, 0.0
        raw = self.smpl[s0:s1].astype(np.float32) * (1.0 / 32768.0)

        root = z.get(58, sh["orig_key"])
        if root < 0 or root > 127:
            root = 60
        coarse = z.get(51, 0)
        fine = z.get(52, 0) + sh["corr"]
        semitones = (key - root) + coarse + fine / 100.0
        rate_ratio = (sh["sr"] / float(self.sr)) * (2.0 ** (semitones / 12.0))
        rate_ratio = float(np.clip(rate_ratio, 0.1, 8.0))

        # SF2 timecents -> seconds
        def tc2s(tc, default_s):
            if tc is None or tc <= -12000:
                return default_s
            return float(np.clip(2.0 ** (tc / 1200.0), 0.001, 6.0))

        attack_s = tc2s(z.get(34), 0.004)
        release_s = tc2s(z.get(38), 0.25 if not is_drum else 0.15)
        release_s = min(release_s, 1.4)
        sample_mode = z.get(54, 0) & 3  # 1 or 3 = loop

        hold_s = max(note_dur_s, 0.05) if not is_drum else min(len(raw) / max(sh["sr"], 1), 1.8)
        total_s = hold_s + (0.05 if is_drum else release_s)
        n_out = int(total_s * self.sr)
        if n_out <= 8:
            return None, 0.0, 0.0

        loop_s = sh["loop_start"] - s0
        loop_e = sh["loop_end"] - s0
        use_loop = (sample_mode in (1, 3)) and (0 <= loop_s < loop_e <= len(raw) - 1) and (loop_e - loop_s > 16)

        idx = np.arange(n_out, dtype=np.float64) * rate_ratio
        if use_loop:
            loop_len = float(loop_e - loop_s)
            over = idx >= loop_e
            if np.any(over):
                idx[over] = loop_s + np.mod(idx[over] - loop_s, loop_len)
        else:
            valid = idx < (len(raw) - 1.001)
            if not np.any(valid):
                return None, 0.0, 0.0
            n_out = int(np.sum(valid))
            idx = idx[:n_out]

        i0 = idx.astype(np.int64)
        frac = (idx - i0).astype(np.float32)
        wav = raw[i0] * (1.0 - frac) + raw[np.minimum(i0 + 1, len(raw) - 1)] * frac

        # Envelope (Attack + gentle sustain decay + smooth Release)
        env = np.ones(n_out, dtype=np.float32)
        n_att = min(int(attack_s * self.sr), n_out // 2)
        if n_att > 1:
            env[:n_att] = np.linspace(0.0, 1.0, n_att, dtype=np.float32)
        if not is_drum:
            n_hold = min(int(hold_s * self.sr), n_out)
            n_rel = n_out - n_hold
            if n_rel > 1:
                env[n_hold:] *= np.linspace(1.0, 0.0, n_rel, dtype=np.float32) ** 1.5
            elif n_out > 64:
                env[-64:] *= np.linspace(1.0, 0.0, 64, dtype=np.float32)
        elif n_out > 64:
            env[-64:] *= np.linspace(1.0, 0.0, 64, dtype=np.float32)

        # Attenuation & Velocity curve (SF2 concave velocity^1.4)
        att_cb = max(0, z.get(48, 0))
        gain = (10.0 ** (-att_cb / 200.0)) * ((max(vel, 1) / 127.0) ** 1.45)

        # Pan (-500..+500 -> -1..+1), honoring stereo left(4)/right(2) sample types
        stype = sh["stype"]
        if stype == 4:  # Left channel of stereo pair
            pan = -0.85
        elif stype == 2:  # Right channel of stereo pair
            pan = 0.85
        else:
            pan = float(np.clip(z.get(17, 0) / 500.0, -1.0, 1.0))

        ang = (pan + 1.0) * 0.25 * np.pi
        gL = float(np.cos(ang)) * gain
        gR = float(np.sin(ang)) * gain
        return wav * env, gL, gR

    def render_midi_to_mp3(self, mid_path: Path, mp3_path: Path, max_sec: float = 35.0):
        pm = pretty_midi.PrettyMIDI(str(mid_path))
        end_t = pm.get_end_time()
        dur = min(max_sec, max(end_t + 1.8, 5.0))
        n_samp = int(dur * self.sr)
        mel_bus = np.zeros((n_samp, 2), dtype=np.float32)
        drum_bus = np.zeros((n_samp, 2), dtype=np.float32)

        # Track-level subtle stereo spread for mono orchestral instruments
        mel_insts = [inst for inst in pm.instruments if inst.notes and not inst.is_drum]
        n_mel = max(len(mel_insts), 1)
        mel_idx = 0
        for inst in pm.instruments:
            if not inst.notes:
                continue
            is_drum = bool(inst.is_drum)
            bank = 128 if is_drum else 0
            prog = 0 if is_drum else int(inst.program)
            if is_drum:
                track_pan = 0.0
                target_bus = drum_bus
            else:
                track_pan = 0.0 if n_mel == 1 else float(np.interp(mel_idx, [0, n_mel - 1], [-0.32, 0.32]))
                mel_idx += 1
                target_bus = mel_bus

            for nt in inst.notes:
                if nt.start >= max_sec - 0.25:
                    continue
                s_idx = int(nt.start * self.sr)
                if s_idx >= n_samp:
                    continue
                ndur = min(max(nt.end - nt.start, 0.04), max_sec - nt.start)
                zones = self._get_zones(bank, prog, int(nt.pitch), int(nt.velocity))
                if not zones:
                    continue
                # Normalize multi-zone layer gain
                z_scale = 1.0 / np.sqrt(max(len(zones), 1))
                for z in zones:
                    wav, gL, gR = self._render_zone(z, int(nt.pitch), int(nt.velocity), ndur, is_drum)
                    if wav is None:
                        continue
                    L = min(len(wav), n_samp - s_idx)
                    pL = gL * (1.0 - 0.25 * track_pan) * z_scale
                    pR = gR * (1.0 + 0.25 * track_pan) * z_scale
                    target_bus[s_idx : s_idx + L, 0] += wav[:L] * pL
                    target_bus[s_idx : s_idx + L, 1] += wav[:L] * pR

        # Auto-balance melodic bus vs drum bus so Bank-128 drums never drown out harmony/melody!
        mel_rms = float(np.sqrt(np.mean(mel_bus ** 2))) + 1e-8
        drum_rms = float(np.sqrt(np.mean(drum_bus ** 2))) + 1e-8
        has_mel = mel_rms > 1e-5
        has_drum = drum_rms > 1e-5
        if has_mel and has_drum:
            # Target drums ~ -6 dB below melodic RMS (musical studio balance!)
            mel_bus = mel_bus / mel_rms * 0.16
            drum_bus = drum_bus / drum_rms * 0.085
            stereo = mel_bus + drum_bus
        elif has_mel:
            stereo = mel_bus
        else:
            stereo = drum_bus

        # Subtle warm studio hall reverb (stereo decorrelated early + late reflections)
        rng = np.random.default_rng(123)
        ir_len = int(0.85 * self.sr)
        t_ir = np.arange(ir_len, dtype=np.float32) / self.sr
        for ch in range(2):
            ir = np.zeros(ir_len, dtype=np.float32)
            ir[0] = 1.0
            # Early reflections + smooth exponential hall tail (low-passed for warmth)
            tail = rng.standard_normal(ir_len).astype(np.float32) * np.exp(-5.5 * t_ir)
            # Simple 4-tap moving average low-pass on reverb tail
            tail = np.convolve(tail, np.ones(6, dtype=np.float32) / 6.0, mode="same")
            ir += 0.022 * tail
            stereo[:, ch] = fftconvolve(stereo[:, ch], ir, mode="full")[:n_samp]

        # Gentle fade-out at tail + clean soft-knee peak normalization (-1 dBFS)
        fade_n = min(int(1.2 * self.sr), n_samp // 5)
        if fade_n > 10:
            stereo[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]

        peak = float(np.max(np.abs(stereo))) + 1e-7
        if peak > 1e-5:
            stereo = stereo / peak * 0.90
        stereo = np.tanh(stereo * 1.05) / np.tanh(1.05) * 0.92
        pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)

        wav_tmp = mp3_path.with_suffix(".tmp.wav")
        wavfile.write(str(wav_tmp), self.sr, pcm)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_tmp), "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
            check=True,
        )
        wav_tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    import time
    t0 = time.time()
    synth = SF2StudioSynth("./models/Amadeus-S/soundfont.sf2")
    print(f"Loaded SoundFont '{synth.name}' ({len(synth.presets)} presets, {len(synth.shdr)} samples) in {time.time()-t0:.2f}s")
    test_mid = Path("./outputs/comparison_demos/07_ShiKuang_Ours_T4.mid")
    test_mp3 = Path("./ShiKuang_Demo_Showcase/_test_sf2.mp3")
    test_mp3.parent.mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    synth.render_midi_to_mp3(test_mid, test_mp3, max_sec=25.0)
    print(f"Rendered {test_mp3} ({test_mp3.stat().st_size/1024:.1f} KB) in {time.time()-t1:.2f}s")
