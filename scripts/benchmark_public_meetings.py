"""Audit local public recordings, or pass --small DIR for paced formal ASR."""
import argparse
import asyncio
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import soundfile as sf

import benchmark_multilingual as bench

RATE = 16000
DIGESTS = {
    "zh.flac": "2a6645787384a1eeac7d72aacf041fdd2861f57e257e92ffc13ada0e0e3eecd7",
    "zh.TextGrid": "a7e060c87f76f6ad51ca1bcd6ae7243942757f25bdcbfc9a628c552d03dcbc4c",
    "de.parquet": "68387a47bab5c84f98f4ec8373cba1266653befbf4056e27eccb64c2e2956f9e",
}


def _mandarin(text: str) -> str:
    intervals = re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*)"', text)
    if len(intervals) != text.count('text = "'):
        raise ValueError("Unexpected TextGrid format")
    turns = []
    for start, end, label in intervals:
        if float(start) < 106 and label:
            if float(end) > 106:
                raise ValueError("Clipped reference")
            turns.append((float(start), label.replace("<sil>", "").replace("<%>", "")))
    return "".join(label for _, label in sorted(turns, key=lambda t: t[0]))


def _german(rows):
    audio, refs = [], []
    for row in rows:
        if not row["is_gold_transcript"] or not row["normalized_text"].strip():
            raise ValueError("Missing German gold reference")
        samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if rate != RATE or samples.ndim != 1 or not samples.size:
            raise ValueError("Expected 16 kHz mono German speech")
        # Direct FLOAT-to-int reads round unscaled values to 0 or +/-1.
        pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype("int16")
        if not pcm.any():
            raise ValueError("Silent German clip")
        audio.append(pcm)
        refs.append(row["normalized_text"])
    return np.concatenate(audio), " ".join(refs)


def _cases(data: Path, ami: Path):
    import pyarrow.parquet as pq

    for name, digest in DIGESTS.items():
        with (data / name).open("rb") as stream:
            h = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
            if h.hexdigest() != digest:
                raise ValueError(f"Wrong source bytes: {name}")

    samples, rate = sf.read(data / "zh.flac", frames=106 * RATE, dtype="int16")
    if rate != RATE or samples.shape != (106 * RATE, 8):
        raise ValueError("Incomplete AISHELL-4 excerpt")
    yield "zh", samples[:, 0], _mandarin((data / "zh.TextGrid").read_text(encoding="utf-8"))

    fixture, = json.loads((ami / "manifest.json").read_text(encoding="utf-8"))["fixtures"]
    samples, rate = sf.read(ami / "ami_en2002a_excerpt.wav", dtype="int16")
    if fixture["id"] != "ami_en2002a" or rate != RATE or samples.shape != (120 * RATE,):
        raise ValueError("Expected AMI EN2002a excerpt")
    yield "en", samples, fixture["ground_truth"]

    rows = next(pq.ParquetFile(data / "de.parquet").iter_batches(batch_size=12))
    yield "de", *_german(rows.to_pylist())


def main():
    """Report input identities and optional scores without exporting speech or text."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("ami", type=Path)
    parser.add_argument("--small", type=Path)
    args = parser.parse_args()
    cases = list(_cases(args.data, args.ami))
    if args.small:
        import onnxruntime
        onnxruntime.disable_telemetry_events()
        adapter = bench._warm_model(args.small)
    with tempfile.TemporaryDirectory() as tmp:
        for language, samples, ref in cases:
            identity = hashlib.sha256(samples.astype("<i2").tobytes() + ref.encode()).hexdigest()
            score = bench.score(language, ref, ref)
            row = dict(language=language, input_sha256=identity, duration_s=len(samples) / RATE,
                       metric=score["metric"], reference_units=score["reference_units"])
            if args.small:
                path = Path(tmp) / f"{language}.wav"
                sf.write(path, samples, RATE)
                with closing(bench.ba.Storage(path.with_suffix(".db"))) as db:
                    hyp, stats = asyncio.run(bench._run(path, adapter, db, language, 0.30))
                row.update(stats)
                row.update(bench.score(language, ref, hyp))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
