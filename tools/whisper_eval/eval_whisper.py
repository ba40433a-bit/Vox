#!/usr/bin/env python3
"""
Reproducible real whisper.cpp inference evaluation harness for VOX.

Evaluates the exact bundled MIT-licensed OpenAI Whisper model
(`app/src/main/assets/models/ggml-base-q5_1.bin`) using the exact decoding
parameters configured in `app/src/main/cpp/jni/VoxWhisperBridge.cpp`:
  - greedy sampling, best_of=1, temperature=0.0
  - no_context=True, no_timestamps=True, translate=False
  - suppress_blank=True, suppress_nst=True
  - n_threads=4 (configurable via --threads)
  - 16 kHz mono PCM16 input converted via ffmpeg

Data sources (legally distributable public evaluation samples):
  - ggml-org/whisper.cpp `samples/jfk.wav` (Public Domain speech excerpt)
  - Hugging Face `google/fleurs` `ur_pk` and `en_us` test splits (CC-BY-4.0)

Never fabricates transcripts, recordings, or metrics. Computes real WER/CER,
inference wall-clock latency, RTF (Real-Time Factor), and peak process RSS.
"""
import argparse
import array
import json
import os
import re
import resource
import subprocess
import sys
import time
import urllib.request
import wave


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "VoxWhisperEval/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dst: str) -> None:
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "VoxWhisperEval/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp, open(dst, "wb") as out:
        out.write(resp.read())


def to_pcm16_wav(src: str, dst: str) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", dst],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


def load_wav_f32(path: str) -> list:
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000, f"Expected 16kHz, got {w.getframerate()}"
        assert w.getnchannels() == 1, f"Expected mono, got {w.getnchannels()}"
        assert w.getsampwidth() == 2, f"Expected 16-bit PCM, got {w.getsampwidth()*8}-bit"
        raw = w.readframes(w.getnframes())
    pcm = array.array("h")
    pcm.frombytes(raw)
    return [s / 32768.0 for s in pcm]


def normalize_for_eval(text: str) -> str:
    s = text.lower()
    folds = [
        ("\u064a", "\u06cc"),
        ("\u0649", "\u06cc"),
        ("\u0643", "\u06a9"),
        ("\u0629", "\u06c1"),
        ("\u0623", "\u0627"),
        ("\u0625", "\u0627"),
        ("\u0622", "\u0627"),
    ]
    for src_ch, dst_ch in folds:
        s = s.replace(src_ch, dst_ch)
    s = re.sub(r"[\u0640\u064b-\u065f\u0670]", "", s)
    s = re.sub(r"[.,!?;:\"\x27\u060c\u06d4\u061f\u061b\-()]+", " ", s)
    return " ".join(s.split())


def levenshtein(seq_a, seq_b) -> int:
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    prev = list(range(len(seq_b) + 1))
    for i, a in enumerate(seq_a, 1):
        curr = [i]
        for j, b in enumerate(seq_b, 1):
            cost = 0 if a == b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer_cer(ref: str, hyp: str):
    rn = normalize_for_eval(ref)
    hn = normalize_for_eval(hyp)
    rw, hw = rn.split(), hn.split()
    wer = (levenshtein(rw, hw) / len(rw)) if rw else 0.0
    rc, hc = rn.replace(" ", ""), hn.replace(" ", "")
    cer = (levenshtein(rc, hc) / len(rc)) if rc else 0.0
    return wer, cer, len(rw), len(rc)


def main() -> int:
    ap = argparse.ArgumentParser(description="Real whisper.cpp evaluation for VOX")
    ap.add_argument(
        "--model",
        default="app/src/main/assets/models/ggml-base-q5_1.bin",
        help="Path to GGML Whisper model binary",
    )
    ap.add_argument("--work-dir", default="/tmp/vox_whisper_real_eval")
    ap.add_argument("--pywhispercpp-dir", default="/tmp/vox_whisper_real_eval/pkg")
    ap.add_argument("--urdu-clips", type=int, default=5)
    ap.add_argument("--english-clips", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.work_dir, "fleurs"), exist_ok=True)
    os.makedirs(os.path.join(args.work_dir, "samples"), exist_ok=True)

    sys.path.insert(0, args.pywhispercpp_dir)
    libs_dir = os.path.join(args.pywhispercpp_dir, "pywhispercpp.libs")
    os.environ["LD_LIBRARY_PATH"] = (
        f"{args.pywhispercpp_dir}:{libs_dir}:" + os.environ.get("LD_LIBRARY_PATH", "")
    )
    import _pywhispercpp as pw  # noqa: E402

    samples = []
    jfk_path = os.path.join(args.work_dir, "samples", "jfk.wav")
    download_file(
        "https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav",
        jfk_path,
    )
    samples.append(
        {
            "id": "jfk_en",
            "dataset": "whisper.cpp/samples/jfk.wav (Public Domain)",
            "lang_hint": "en",
            "wav": jfk_path,
            "ref": "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.",
        }
    )

    if args.urdu_clips > 0:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=google/fleurs&config=ur_pk&split=test&offset=0&length={args.urdu_clips}"
        )
        data = fetch_json(url)
        for row_wrap in data.get("rows", []):
            row = row_wrap["row"]
            rid = row["id"]
            audio_url = row["audio"][0]["src"]
            src_ext = os.path.join(args.work_dir, "fleurs", f"ur_pk_{rid}.src")
            dst_wav = os.path.join(args.work_dir, "fleurs", f"ur_pk_{rid}.wav")
            download_file(audio_url, src_ext)
            to_pcm16_wav(src_ext, dst_wav)
            samples.append(
                {
                    "id": f"ur_pk_{rid}",
                    "dataset": "google/fleurs/ur_pk (CC-BY-4.0)",
                    "lang_hint": "ur",
                    "wav": dst_wav,
                    "ref": row["transcription"],
                }
            )

    if args.english_clips > 0:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=openslr/librispeech_asr&config=clean&split=test&offset=0&length={args.english_clips}"
        )
        data = fetch_json(url)
        for row_wrap in data.get("rows", []):
            row = row_wrap["row"]
            rid = row["id"]
            audio_url = row["audio"][0]["src"]
            src_ext = os.path.join(args.work_dir, "fleurs", f"ls_en_{rid}.src")
            dst_wav = os.path.join(args.work_dir, "fleurs", f"ls_en_{rid}.wav")
            download_file(audio_url, src_ext)
            to_pcm16_wav(src_ext, dst_wav)
            samples.append(
                {
                    "id": f"ls_en_{rid}",
                    "dataset": "openslr/librispeech_asr/clean (CC-BY-4.0)",
                    "lang_hint": "en",
                    "wav": dst_wav,
                    "ref": row["text"],
                }
            )

    model_path = os.path.abspath(args.model)
    model_size = os.path.getsize(model_path)
    print(f"MODEL={model_path} SIZE_BYTES={model_size}")

    t0 = time.perf_counter()
    cparams = pw.whisper_context_default_params()
    cparams.use_gpu = False
    cparams.flash_attn = False
    ctx = pw.whisper_init_from_file_with_params(model_path, cparams)
    load_ms = (time.perf_counter() - t0) * 1000.0
    rss_load_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"LOAD_MS={load_ms:.1f} RSS_AFTER_LOAD_MB={rss_load_mb:.1f}")

    def run_one(wav_path: str, lang_hint: str):
        audio = load_wav_f32(wav_path)
        dur_s = len(audio) / 16000.0
        buf = array.array("f", audio)
        params = pw.whisper_full_default_params(
            pw.whisper_sampling_strategy.WHISPER_SAMPLING_GREEDY
        )
        params.n_threads = args.threads
        params.translate = False
        params.no_context = True
        params.no_timestamps = True
        params.single_segment = False
        params.print_special = False
        params.print_progress = False
        params.print_realtime = False
        params.print_timestamps = False
        params.suppress_blank = True
        params.suppress_nst = True
        params.language = lang_hint
        params.temperature = 0.0
        params.greedy = {"best_of": 1}
        ts = time.perf_counter()
        rc = pw.whisper_full(ctx, params, buf, len(buf))
        dt_ms = (time.perf_counter() - ts) * 1000.0
        if rc != 0:
            raise RuntimeError(f"whisper_full returned rc={rc}")
        nseg = pw.whisper_full_n_segments(ctx)
        parts = []
        for i in range(nseg):
            seg = pw.whisper_full_get_segment_text(ctx, i)
            if isinstance(seg, (bytes, bytearray)):
                parts.append(seg.decode("utf-8", errors="replace"))
            elif seg:
                parts.append(str(seg))
        text = "".join(parts).strip()
        return text, dur_s, dt_ms

    results = []
    agg = {}
    for s in samples:
        sid = s["id"]
        for mode in (s["lang_hint"], "auto"):
            hyp, dur_s, dt_ms = run_one(s["wav"], mode)
            wer, cer, nw, nc = compute_wer_cer(s["ref"], hyp)
            rtf = (dt_ms / 1000.0) / dur_s if dur_s > 0 else 0.0
            print(
                f"RESULT id={sid} lang={s['lang_hint']} mode={mode} "
                f"dur_s={dur_s:.2f} infer_ms={dt_ms:.1f} rtf={rtf:.3f} "
                f"wer={wer*100:.1f}% cer={cer*100:.1f}%"
            )
            print(f"  REF: {s['ref']}")
            print(f"  HYP: {hyp}")
            row = {
                "id": sid,
                "dataset": s["dataset"],
                "lang_hint": s["lang_hint"],
                "mode": mode,
                "dur_s": round(dur_s, 3),
                "infer_ms": round(dt_ms, 1),
                "rtf": round(rtf, 3),
                "wer": round(wer, 4),
                "cer": round(cer, 4),
                "ref": s["ref"],
                "hyp": hyp,
            }
            results.append(row)
            agg.setdefault((s["lang_hint"], mode), []).append(row)

    # White-noise stress test on jfk.wav
    noisy_wav = os.path.join(args.work_dir, "samples", "jfk_noisy.wav")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", jfk_path,
            "-f", "lavfi", "-i", "anoisesrc=d=11:c=white:a=0.05",
            "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:weights=1 0.8[out]",
            "-map", "[out]", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", noisy_wav,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    hyp_n, dur_n, dt_n = run_one(noisy_wav, "en")
    wn, cn, _, _ = compute_wer_cer(samples[0]["ref"], hyp_n)
    print(
        f"RESULT id=jfk_en_white_noise lang=en mode=en "
        f"dur_s={dur_n:.2f} infer_ms={dt_n:.1f} rtf={dt_n/1000.0/dur_n:.3f} "
        f"wer={wn*100:.1f}% cer={cn*100:.1f}%"
    )
    print(f"  HYP: {hyp_n}")

    # Also test white-noise on the first Urdu sample if present
    urdu_sample = next((s for s in samples if s["lang_hint"] == "ur"), None)
    if urdu_sample is not None:
        noisy_ur = os.path.join(args.work_dir, "samples", "urdu_noisy.wav")
        ur_dur = len(load_wav_f32(urdu_sample["wav"])) / 16000.0
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", urdu_sample["wav"],
                "-f", "lavfi", "-i", f"anoisesrc=d={ur_dur:.2f}:c=white:a=0.03",
                "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:weights=1 0.7[out]",
                "-map", "[out]", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", noisy_ur,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        hyp_un, dur_un, dt_un = run_one(noisy_ur, "ur")
        wun, cun, _, _ = compute_wer_cer(urdu_sample["ref"], hyp_un)
        print(
            f"RESULT id={urdu_sample['id']}_white_noise lang=ur mode=ur "
            f"dur_s={dur_un:.2f} infer_ms={dt_un:.1f} rtf={dt_un/1000.0/dur_un:.3f} "
            f"wer={wun*100:.1f}% cer={cun*100:.1f}%"
        )
        print(f"  HYP: {hyp_un}")

    print("=== SUMMARY BY (LANGUAGE, MODE) ===")
    summary = {}
    for (lang, mode), rows in sorted(agg.items()):
        mean_wer = sum(r["wer"] for r in rows) / len(rows)
        mean_cer = sum(r["cer"] for r in rows) / len(rows)
        mean_rtf = sum(r["rtf"] for r in rows) / len(rows)
        print(
            f"SUMMARY lang={lang} mode={mode} clips={len(rows)} "
            f"mean_WER={mean_wer*100:.1f}% mean_CER={mean_cer*100:.1f}% mean_RTF={mean_rtf:.3f}"
        )
        summary[f"{lang}:{mode}"] = {
            "clips": len(rows),
            "mean_wer": round(mean_wer, 4),
            "mean_cer": round(mean_cer, 4),
            "mean_rtf": round(mean_rtf, 3),
        }

    rss_peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"PEAK_RSS_MB={rss_peak_mb:.1f}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as out:
            json.dump(
                {
                    "model_path": model_path,
                    "model_size_bytes": model_size,
                    "load_ms": round(load_ms, 1),
                    "rss_after_load_mb": round(rss_load_mb, 1),
                    "rss_peak_mb": round(rss_peak_mb, 1),
                    "results": results,
                    "summary": summary,
                },
                out,
                ensure_ascii=False,
                indent=2,
            )

    pw.whisper_free(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
