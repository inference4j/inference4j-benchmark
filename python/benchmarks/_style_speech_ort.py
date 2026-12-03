"""Kitten TTS 2 and Kokoro on onnxruntime, with the steps of inference4j's StyleSpeechModel.

Shared by bench_kitten_ort.py and bench_kokoro_ort.py. The phonemizer is misaki's English G2P
(`misaki.en.G2P(trf=False, british=False, fallback=None)`), the front end inference4j's EnglishPhonemizer ports. The
rest follows StyleSpeechModel and the model's config.json: chunking (whole text if its phonemes fit one chunk, else
sentence split, wrap at the last space, greedy packing), input ids (prefix + vocab ids, unknown symbols dropped +
suffix), style row, one graph run per chunk, then clip, framing-token trim, fades and a silence gap between chunks.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from harness import inference4j_model_file, ort_session


@dataclass
class StyleConfig:
    sample_rate: int
    vocab: dict[str, int]
    prefix_ids: list[int]
    suffix_ids: list[int]
    filter_phonemes: bool
    max_phonemes: int
    sentence_split: re.Pattern
    style_rows: int
    style_dim: int
    style_row_from_tokens: bool  # Kitten: len(input_ids) - 1; Kokoro: len(phonemes) - 1
    speed: float
    default_voice: str
    voice_files: dict[str, str]
    samples_per_frame: int = 0
    clip_min: float = float("-inf")
    clip_max: float = float("inf")
    trim_start: bool = False
    trim_end: bool = False
    fade_max: int = 0
    fade_divisor: int = 1
    gap_samples: int = 0


def kitten_config(root: dict) -> StyleConfig:
    framing, post = root["framing"], root["postprocessing"]
    rate = root["sample_rate"]
    return StyleConfig(
        sample_rate=rate, vocab=root["vocab"], prefix_ids=framing["prefix_ids"], suffix_ids=framing["suffix_ids"],
        filter_phonemes=framing.get("unknown_symbols", "drop") == "drop",
        max_phonemes=framing["max_phonemes_per_chunk"],
        # Java lookbehind syntax is valid in Python re as well
        sentence_split=re.compile(framing["sentence_split_regex"]),
        style_rows=root["style"]["rows"], style_dim=root["style"]["dim"], style_row_from_tokens=True,
        speed=root.get("speed", {}).get("default", 1.0), default_voice=root["default_voice"],
        voice_files={v["id"]: v["file"] for v in root["voices"]},
        samples_per_frame=post["samples_per_frame"], clip_min=post.get("clip_min", float("-inf")),
        clip_max=post.get("clip_max", float("inf")), trim_start=post.get("trim_start_token_after_first_chunk", False),
        trim_end=post.get("trim_end_token", False), fade_max=post.get("fade_max_samples", 0),
        fade_divisor=post.get("fade_length_divisor", 1),
        gap_samples=int(post.get("chunk_gap_seconds", 0) * rate))


def kokoro_config(root: dict) -> StyleConfig:
    return StyleConfig(
        sample_rate=root["sample_rate"], vocab=root["vocab"], prefix_ids=[root["start_token_id"]],
        suffix_ids=[root["end_token_id"]], filter_phonemes=False, max_phonemes=root["max_phonemes"],
        sentence_split=re.compile(r"(?<=[.!?…])\s+"), style_rows=root["style_rows"], style_dim=root["style_dim"],
        style_row_from_tokens=False, speed=root.get("default_speed", 1.0), default_voice=root["default_voice"],
        voice_files={k: v["file"] for k, v in root["voices"].items()})


class StyleSpeechOrt:
    """One model: config, onnxruntime session, the default voice pack and a misaki G2P."""

    def __init__(self, repo: str, config_fn):
        from misaki import en

        root = json.loads(inference4j_model_file(repo, "config.json").read_text(encoding="utf-8"))
        self.config = config_fn(root)
        c = self.config
        self.session = ort_session(inference4j_model_file(repo, "model.onnx"))
        self.pack = np.fromfile(inference4j_model_file(repo, c.voice_files[c.default_voice]),
                                dtype="<f4").reshape(c.style_rows, c.style_dim)
        self.g2p = en.G2P(trf=False, british=False, fallback=None)

    def phonemize(self, text: str) -> str:
        return self.g2p(text)[0]

    def _filter(self, phonemes: str) -> str:
        if not self.config.filter_phonemes:
            return phonemes
        return "".join(ch for ch in phonemes if ch in self.config.vocab)

    @staticmethod
    def _wrap(phonemes: str, limit: int) -> list[str]:
        pieces, rest = [], phonemes.strip()
        while len(rest) > limit:
            cut = rest.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            pieces.append(rest[:cut])
            rest = rest[cut:].strip()
        if rest:
            pieces.append(rest)
        return pieces

    def chunks(self, text: str) -> list[str]:
        limit = self.config.max_phonemes
        whole = self._filter(self.phonemize(text)).strip()
        if len(whole) <= limit:
            return [whole] if whole else []
        chunks, current = [], ""
        for sentence in self.config.sentence_split.split(text):
            if not sentence.strip():
                continue
            for piece in self._wrap(self._filter(self.phonemize(sentence)), limit):
                if current and len(current) + 1 + len(piece) > limit:
                    chunks.append(current)
                    current = ""
                current = f"{current} {piece}" if current else piece
        if current:
            chunks.append(current)
        return chunks

    def _chunk(self, phonemes: str, first: bool) -> np.ndarray:
        c = self.config
        ids = c.prefix_ids + [c.vocab[ch] for ch in phonemes if ch in c.vocab] + c.suffix_ids
        base = len(ids) - 1 if c.style_row_from_tokens else len(phonemes) - 1
        style = self.pack[max(0, min(base, c.style_rows - 1))]
        outputs = self.session.run(None, {
            "input_ids": np.array([ids], dtype=np.int64),
            "style": style[None].astype(np.float32),
            "speed": np.array([c.speed], dtype=np.float32),
        })
        names = [o.name for o in self.session.get_outputs()]
        w = np.clip(outputs[names.index("waveform")].reshape(-1).astype(np.float32), c.clip_min, c.clip_max)
        if c.samples_per_frame > 0 and "durations" in names and (c.trim_start or c.trim_end):
            dur = outputs[names.index("durations")].reshape(-1)
            if len(dur):
                frame = c.samples_per_frame
                lead = 0 if first or not c.trim_start else max(0, int(dur[0]) - 1) * frame
                trail = max(0, int(dur[-1]) - 1) * frame if c.trim_end else 0
                if lead + trail + frame < len(w):
                    w = w[lead:len(w) - trail]
        w = np.ascontiguousarray(w)
        fade = min(c.fade_max, len(w) // c.fade_divisor)
        if fade > 0:
            w[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            w[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        return w

    def synthesize(self, text: str) -> np.ndarray:
        parts = [self._chunk(ps, i == 0) for i, ps in enumerate(self.chunks(text))]
        if not parts:
            return np.zeros(0, dtype=np.float32)
        gap = np.zeros(self.config.gap_samples, dtype=np.float32)
        out = [parts[0]]
        for p in parts[1:]:
            out += [gap, p]
        return np.concatenate(out)


def model_dir(repo: str) -> Path:
    return inference4j_model_file(repo, "config.json").parent
