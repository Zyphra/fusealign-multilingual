# fusealign-multilingual

Word-level forced alignment with FuseAlign, as a PyTorch package (`torch.hub` or pip) and a native C++ port on
ggml. FuseAlign ([Vaidya et al., 2026](https://arxiv.org/abs/2609.33650)) is not a CTC model. A joint audio/text
transformer reads the waveform and the UTF-8 bytes of the transcript and predicts, per word, a start and an end on
a 1 ms grid plus a presence probability. The weights are Zyphra's multilingual FuseAlign noisy student (step
60,000); see [Model](#model).

## Usage

```python
import soundfile as sf
import torch

aligner = torch.hub.load("Zyphra/fusealign-multilingual", "fusealign", trust_repo=True, device="cuda")
wav, sr = sf.read("SA1.wav", dtype="float32")  # TIMIT's SA1 sentence
words = aligner.align(torch.from_numpy(wav), sr, "she had your dark suit in greasy wash water all year")
# [WordAlignment(word='she', start=0.162, end=0.37, presence=0.99..., placed=True), ...]
```

Or install the package:

```
pip install git+https://github.com/Zyphra/fusealign-multilingual.git
```

```python
from fusealign_hub import load_aligner

aligner = load_aligner(device="cuda")
```

Requirements: `torch`, `torchaudio`, `transformers` (>= 4.57, for Dia's encoder), `safetensors`, `huggingface_hub`
and `silero-vad` (>= 6.2.3). pip installs them; with `torch.hub`, install them yourself (`torchaudio` is imported
only when the input is not 16 kHz). The first load downloads one 1.34 GB file from the Hugging Face repo
[`Zyphra/fusealign`](https://huggingface.co/Zyphra/fusealign); Dia's 4.7 GB shard is not needed.
`checkpoint="path.safetensors"` (in `load_aligner` or `torch.hub.load`) loads a local file instead.

```python
# Several clips share length-sorted, padded forwards.
batches = aligner.align_batch([wav_a, wav_b], 16000, ["first transcript", "second one"])

# Raw model output for 16 kHz mono waveforms and pre-split words: per item,
# (intervals, presence) with None for words the model did not place.
[(intervals, presence)] = aligner.intervals_batch([wav16k], [["she", "had", "your"]])

# Pre-segmented tokens for Chinese, Japanese, Cantonese and Thai (no whitespace inside a token).
words = aligner.align(wav, 16000, ["我们", "今天", "去", "公园"])

# Long-form with known utterance times: per-token guide times for asr_words.
from fusealign_hub import guide_words
asr = guide_words([{"text": "hello there", "start": 0.4, "end": 1.1}, ...])
words = aligner.align(long_wav, 16000, transcript, asr_words=asr)
```

- A transcript is a string (tokens are `transcript.split()`) or a list of tokens. Callers segment
  CJK and Thai themselves; the model was trained on segmented words joined by spaces.
- Recordings over 30 s, or transcripts over 1022 UTF-8 bytes, are aligned long-form (paper
  Appendix G.3). Approximate word times route the words into 26 s cores with 2 s of context; Silero
  VAD picks the cuts; chunk predictions are stitched.
  - `asr_words=None` (default) runs Whisper large-v3 once on the recording. `language` is
    Whisper's language (`"en"`, `"ja"`, ...); `None` auto-detects.
  - `asr_words=[]` uses the VAD character-time map instead (no Whisper).
  - A list of `{"word", "start", "end"}` dicts supplies the anchors directly (`guide_words`).
  - A token no 1022-byte chunk can hold is left unplaced instead of failing the recording.

### Output fields

`WordAlignment(word, start, end, presence, placed)`, one per token, in order. Times are seconds.

| Field | Meaning |
| --- | --- |
| `start`, `end` | The model's interval, or the uniform fallback when `placed` is False |
| `presence` | Model probability that the word is in the audio (0 for punctuation and unroutable tokens) |
| `placed` | False when presence < 0.1, the clip is under one 512-sample patch, the token could not be routed, or the token is punctuation only |

Unplaced words split the gap between their placed neighbours equally (the paper's fallback); a
leading gap starts at 0 and a trailing gap ends at the clip's duration. Punctuation-only tokens
are zero-width at the previous token's end. There is no snapping and no order repair.

## Model

A reproduction of FuseAlign by Zyphra: one multilingual noisy student (Xie et al., 2020), trained 60,000 steps from the
multilingual model's CJK fine-tune on about 25,000 h of audio in 73 languages. A teacher per language labels most of
it on clean audio: an English noisy student for English, the CJK fine-tune for the rest, with pause edges outside CJK
from MMS forced alignment wherever that finds a pause of 100 ms or more. Gentle-labelled English and corrected CJK
labels make up the other 2,400 h. The student learns the labels from augmented audio. The network
follows the paper: a 12-layer, 1024-wide joint transformer over 32 ms audio patches and the frozen text encoder of
[Dia](https://huggingface.co/nari-labs/Dia-1.6B-0626), with convolutional refinement to a 1 ms grid and a presence head.

Against [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) on the same clips,
transcripts and references, with the paper's metrics. A boundary's asymmetric error is the speech it cuts from its
word or takes from a neighbour; time inside an adjacent pause costs nothing. "% >t ms" is the % of words with either
boundary's asymmetric error above t ms; "Mean asym." averages that error over all boundaries. Lower is better (bold =
better per corpus).

| Corpus | Model | % >25 ms | % >50 ms | % >300 ms | Mean asym. (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| TIMIT | FuseAlign | **51.74** | **7.92** | **0.01** | **18.39** |
| | Qwen3-FA | 63.88 | 20.17 | 0.04 | 24.46 |
| Buckeye | FuseAlign | **46.28** | **7.23** | **0.40** | **27.32** |
| | Qwen3-FA | 67.54 | 24.60 | 2.67 | 125.46 |
| [Buckeye AlignBench-like](https://huggingface.co/datasets/Zyphra/buckeye-alignbench) | FuseAlign | **52.38** | **13.71** | **1.57** | **53.87** |
| | Qwen3-FA | 77.39 | 43.68 | 10.10 | 1009.48 |
| AMI-silver | FuseAlign | **61.29** | **34.22** | **13.44** | **132.85** |
| | Qwen3-FA | 84.57 | 58.22 | 24.13 | 230.22 |
| TIMIT-long | FuseAlign | **51.77** | **8.21** | **0.01** | **18.39** |
| | Qwen3-FA | 63.54 | 20.04 | 0.05 | 24.16 |
| BZNSYP Mandarin (gold) | FuseAlign | **31.90** | **15.44** | 0.07 | **21.06** |
| | Qwen3-FA | 66.64 | 28.04 | **0.01** | 24.76 |
| Seoul Corpus Korean (gold) | FuseAlign | **48.07** | **22.43** | **1.99** | **29.02** |
| | Qwen3-FA | 70.89 | 33.58 | 2.19 | 38.75 |
| FLEURS Mandarin | FuseAlign | **49.49** | 17.97 | 1.32 | 29.17 |
| | Qwen3-FA | 60.67 | **11.06** | **0.96** | **26.95** |
| FLEURS Japanese | FuseAlign | **38.65** | 13.34 | 0.64 | **20.82** |
| | Qwen3-FA | 61.49 | **8.38** | **0.59** | 23.38 |
| FLEURS Korean | FuseAlign | **34.83** | **7.80** | **0.22** | **15.74** |
| | Qwen3-FA | 59.39 | 11.53 | 1.23 | 24.12 |
| FLEURS Spanish | FuseAlign | **46.68** | 15.43 | **0.78** | **23.45** |
| | Qwen3-FA | 61.92 | **11.71** | 1.32 | 26.57 |
| FLEURS Portuguese | FuseAlign | **52.70** | **9.20** | **0.38** | 37.13 |
| | Qwen3-FA | 61.83 | 10.24 | 0.65 | **24.04** |
| FLEURS French | FuseAlign | **55.10** | 13.34 | **0.67** | **24.60** |
| | Qwen3-FA | 63.00 | **12.35** | **0.67** | 25.50 |
| FLEURS German | FuseAlign | **50.11** | 13.99 | **0.81** | **25.58** |
| | Qwen3-FA | 63.76 | **13.91** | 0.90 | 28.85 |
| FLEURS Russian | FuseAlign | **40.86** | **10.60** | **0.19** | **18.34** |
| | Qwen3-FA | 62.05 | 11.18 | 0.31 | 22.63 |

- Every reference word is scored; a word a system leaves unplaced gets the fallback interval described under
  [Output fields](#output-fields).
- FuseAlign ran through this package on CUDA with `batch_size=1`; AMI-silver, TIMIT-long and Buckeye
  AlignBench-like, the sets with long-form clips, with cached Whisper large-v3 words as `asr_words`.
- Qwen3-FA ran through qwen-asr 0.0.6's `Qwen3ForcedAligner.align` in bf16, one whole clip per call (all under its
  180 s limit), on the words joined by spaces. A word spans the units qwen-asr cut from it (CJK characters, Japanese
  and Korean sub-words). Its boundaries fall on an 80 ms grid.
- Buckeye AlignBench-like: 300 synthetic clips (3.89 h, 43,467 reference tokens) spliced from VAD-cleaned Buckeye
  turns (Pitt et al., 2007, Ohio State University) with one or two speakers, stratified recording conditions (75 clean
  and 45 each of noise, reverb, noise+reverb, telephone and clipping), spoken numbers merged into written tokens, and
  a controlled absent-word split (`perturbed_*`: 4.36% absent words; FuseAlign 15.16% >50 ms, 96.29% precision,
  98.98% recall, 16.46% absent-word TN rate vs Qwen3-FA 46.22% >50 ms, 0.00% TN rate). It approximates the paper's
  AlignBench set; it is not the original.
- FLEURS references are Montreal Forced Aligner output, not hand labels; BZNSYP's are hand-labelled.
- Seoul Corpus: spontaneous interviews of 40 speakers with hand-corrected word boundaries. Clips are the
  interviewee's turns, split at interviewer speech, unintelligible or redacted spans and laughed words, and packed
  into clips of at most 30 s, cut at pause midpoints (8,786 clips, 226,136 words, 31.9 h). The labeller behind the
  Korean training labels has one 7.1 ms offset fitted on speakers s01–s20; on s21–s40 alone the % >50 ms rates are
  22.13 (FuseAlign) and 31.84 (Qwen3-FA).

The word metrics of MFA 3.0 ([McAuliffe et al., 2026](https://arxiv.org/abs/2606.18466), after Rousso et al., 2024)
on the same TIMIT, Buckeye and Buckeye AlignBench-like predictions: the % of word starts within t ms of the reference
start, and the mean absolute start error. Ends are not scored, and time in a pause counts like any other. Higher % and
lower mean error are better (bold = better per corpus).

| Corpus | Model | Mean start error (ms) | ≤10 ms | ≤25 ms | ≤50 ms | ≤100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TIMIT | FuseAlign | **23.36** | **24.59** | **60.82** | **93.37** | **99.43** |
| | Qwen3-FA | 29.74 | 20.59 | 51.00 | 84.07 | 98.28 |
| Buckeye | FuseAlign | **37.41** | **26.22** | **63.09** | **92.47** | **98.54** |
| | Qwen3-FA | 155.31 | 21.65 | 52.19 | 83.70 | 94.98 |
| [Buckeye AlignBench-like](https://huggingface.co/datasets/Zyphra/buckeye-alignbench) | FuseAlign | **51.07** | **25.43** | **60.57** | **89.44** | **96.65** |
| | Qwen3-FA | 1019.52 | 17.74 | 42.02 | 69.78 | 83.86 |

The clips are those of the table above: all 6,300 TIMIT utterances (54,387 words), which MFA 3.0 also uses,
2,478 Buckeye clips (145,762 words) and the 300 Buckeye AlignBench-like clips (43,467 tokens). MFA 3.0 cuts its own
Buckeye utterances at 300 ms pauses and drops those with unknown or cut-off words, so its Buckeye numbers are not on
the same clips.

Two public benchmarks also score this package (`fc17172`) against hand-labelled word boundaries:

- [FA-Bench](https://github.com/olewave/fa-bench), Olewave's benchmark of word and phone timestamps on TIMIT and
  Buckeye, clean and under reverb, noise, music and babble. Current standings are on the
  [FA-Bench leaderboard](https://olewave.com/en/leaderboard/fa-bench).
- The [Nyra Speech Timing Benchmark](https://github.com/nyrahealth/nyra_speech_timing_benchmark), word timestamp
  accuracy and speed on conversational (Buckeye), stuttered (FluencyBank) and noisy read speech (TIMIT); its
  leaderboard is in the repo's README.

## Performance

- Clips and long-form chunks are stable-sorted by length and forwarded in padded groups of at most
  `batch_size` items (default 64) and 960 s of padded audio. Every mask is per sample, including
  the refinement heads' convolutions, so a clip's outputs do not depend on its batch companions
  beyond bf16 rounding. Batches are not bit-identical to `batch_size=1`, because bf16 GEMM
  rounding depends on the batch shape (Buckeye mean asymmetric error 27.32 → 27.36 ms).
  `aligner.batch_size = 1` reproduces the per-clip outputs exactly.
- On CUDA the weights autocast would cast to bf16 on every forward are stored in bf16
  (bit-identical, ~200 fewer cast kernels per forward).
- Silero VAD runs vectorized: the STFT and encoder over every frame of a 131 s block at once, the
  LSTM over the sequence. ~20x faster than the streaming loop on CPU; it agrees with the JIT model
  to ~2e-6, not bit for bit.
- All chunks of a long recording go through one batched forward.
- `compile_model=True` wraps the network in `torch.compile(dynamic=True)`: -20% forward time on
  corpus-like shapes (mean asymmetric error 24.36 → 24.35 ms on 400 Buckeye clips), at ~70 s of compilation on a
  cold cache (~11 s warm) and ~30 s per new specialization. Worth it only in long-running processes;
  compiled outputs are not bit-identical to eager (256 TIMIT clips: 4,469 of 4,470 edges within 20 ms of
  eager, the other 62 ms off). Inductor's coalesce tiling analysis is turned off for this compile: on torch 2.11 it
  fails an assertion on the model's dynamic shapes.

## Use as a git submodule

```
git submodule add https://github.com/Zyphra/fusealign-multilingual.git third_party/fusealign-multilingual
uv add --editable ./third_party/fusealign-multilingual     # or: pip install -e third_party/fusealign-multilingual
```

Then `from fusealign_hub import load_aligner` as above, or, without installing it,
`torch.hub.load("third_party/fusealign-multilingual", "fusealign", source="local")`. Fresh clones of the
consumer need `git submodule update --init`.

The package pins only lower bounds; the consumer's own torch pin and index win. The package's
`[tool.uv]` constraint-dependencies apply only when it is the uv project itself.

## Checkpoint format

One safetensors file: `model.*` (FuseAlign, fp32) and `text_encoder.*` (the 98 Dia encoder
tensors, bf16). The metadata holds `format` (`fusealign-hub/1`), `model_args` and
`text_encoder_config` (JSON), `text_encoder_repo` and `step`. `scripts/build_checkpoint.py` builds it from a
training export (a `torch.save` dict with `step`, `model` and `model_args`; the training code is not part of
this repo) and Dia's first shard, and optionally uploads it:

```
uv run python scripts/build_checkpoint.py --export path/to/step_60000.pt \
  --out dist/fusealign-multilingual-ns4-step60000.safetensors [--push Zyphra/fusealign]
```

## Native ggml version

`ggml/` is a C++17 port of the aligner on [ggml](https://github.com/ggml-org/ggml), the submodule
`ggml/ggml` pinned to v0.27.0 (`a05c9922`). It runs the FuseAlign network, the Dia text encoder,
Silero VAD and the long-form routing natively, on CPU or CUDA, without Python. It has no Whisper:
long-form recordings are routed by anchors the caller supplies, or else by the VAD character-time map
(the Python `asr_words=[]` path), which is less accurate (below). Each clip or long-form chunk is
its own forward, as in Python with `batch_size=1`.

### Build and models

```
git submodule update --init ggml/ggml
cmake -B ggml/build -S ggml && cmake --build ggml/build -j                           # CPU
cmake -B ggml/build-cuda -S ggml -DGGML_CUDA=ON && cmake --build ggml/build-cuda -j  # CUDA
hf download Zyphra/fusealign fusealign-multilingual-ns4-step60000-f32.gguf --local-dir models
```

CUDA builds target sm_90 (H100) unless `-DCMAKE_CUDA_ARCHITECTURES=...` says otherwise (for example `86` or `89`).

| GGUF | Size | Weights |
| --- | ---: | --- |
| `fusealign-multilingual-ns4-step60000-f32.gguf` | 1.35 GB | FuseAlign F32, Dia BF16, VAD F32 (the safetensors numbers) |
| `fusealign-multilingual-ns4-step60000-q8_0.gguf` | 0.51 GB | Transformer matmuls Q8_0 (FuseAlign blocks, `text_proj`, Dia attention and MLP); other Dia tensors BF16; the rest F32 |

Both are in [`Zyphra/fusealign`](https://huggingface.co/Zyphra/fusealign). `scripts/convert_gguf.py
--outtype {f32,q8_0} [-o OUT]` writes them from the safetensors checkpoint (default
`dist/<checkpoint stem>-<outtype>.gguf`; `uv run python scripts/convert_gguf.py ...`; `gguf` is in the dev
group). On CUDA the weights Python's autocast casts to bf16 run as BF16, everything else F32.

### CLI

```
ggml/build-cuda/fusealign-cli -m models/fusealign-multilingual-ns4-step60000-f32.gguf \
  -a SA1.wav --text "she had your dark suit in greasy wash water all year"
# [{"word": "she", "start": 0.183, "end": 0.353, "presence": 0.99..., "placed": true}, ...]
ggml/build-cuda/fusealign-cli -m MODEL.gguf -a clip.wav --tokens '["我们", "今天", "去", "公园"]'
ggml/build-cuda/fusealign-cli -m MODEL.gguf --batch inputs.jsonl -o out.jsonl [--anchors asr.jsonl]
```

- **Single mode** prints one `{"word","start","end","presence","placed"}` per token. It takes any
  sample rate (resampled as `torchaudio.functional.resample` does), and the same fields and fallback
  rules as `align`.
- **Batch mode** reads JSON lines `{"clip_id","audio"}` plus one of:
  - `"text"` or `"tokens"`: the output row holds `"words"`, as in single mode.
  - `"words"`: the output row holds raw `"intervals"` (null when unplaced) and `"presence"`, as
    `intervals_batch` gives. The audio must be 16 kHz.

  A row that fails, including a line that is not valid JSON, is written as `{"clip_id","error"}` and the
  exit status is 1.
- **Anchors** for long-form audio are a row's `"anchors": [{"word","start","end"}]` (for example
  `guide_words` output), or `--anchors FILE` of JSON lines `{"clip_id","words":[...]}`, such as cached
  Whisper words.
- `-d auto|cpu|cuda|cuda:N` picks the device (default: CUDA if present); `-t N` sets CPU threads.

The C++ API is `ggml/src/fusealign.h`: `fusealign::Aligner` with `intervals(...)` and
`align(...)`, linked from the static library `fusealign`.

### Accuracy and speed

Measured on one H100 against the Python package's predictions on the same eval sets (Python on CUDA, one clip
per forward). Batches were the full eval sets; TIMIT-long used cached Whisper anchors.

| | TIMIT % >50 | BZNSYP % >50 | TIMIT-long % >50 | Edges within 20 ms (TIMIT / BZNSYP) | TIMIT clips/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python | 7.92 ± 0.23 | 15.44 ± 0.26 | 8.21 ± 0.45 | — | 81 (b1), 950 (b64) |
| ggml f32, CUDA | 7.94 | 15.44 | 8.15 | 99.985% / 99.950% | 129 |
| ggml q8_0, CUDA | 7.94 | 15.48 | 8.12 | 99.960% / 99.590% | 135 |

- **Not bit-identical on CUDA.** About two thirds of the intervals are identical (f32; q8_0 59–68%); the rest move
  by a few ms, because torch's bf16 rounding can't be reproduced. Python itself differs from its CUDA run by as
  much on CPU.
- **CPU** (f32, 16 threads): 0.55 s per TIMIT clip. On the first 500 TIMIT clips 99.977% of edges
  are within 20 ms of the Python predictions; on the first 200, all are within 5 ms of Python's
  CPU path.
- **q8_0** is a third of the size with the same scores, but no faster on an H100.
- **Long-form without anchors (VAD character map):** TIMIT-long % >50 is 8.72 (Python's same path 8.73), against
  8.15 with Whisper anchors, but 0.56% of words are off by more than 300 ms (0.01% with anchors) and the mean
  asymmetric error is 56.6 ms (18.4 ms with anchors). Supply anchors whenever you have them.

### ggml tests

```
ctest --test-dir ggml/build                                    # long-form, text, WAV and resampling unit tests
uv run --with soundfile python ggml/tests/host/host_parity.py   # VAD, long-form, resampling, WAV, Unicode vs Python
uv run --with soundfile python ggml/tests/model/model_parity.py --help  # network vs Python on your clips
```

`host_parity.py --eval-dir DIR` adds real recordings (layout in its docstring); without it, only the seeded
random, synthetic and Unicode cases run.

## Tests

```
uv run pytest -q
```

The development environment (`uv sync`) is locked to Python 3.12, torch and torchaudio 2.9.1 (PyPI's cu128
build), transformers 4.57.3, safetensors 0.7.0 and huggingface-hub 0.36.0, through `[tool.uv]
constraint-dependencies`. Those constraints do not apply to consumers.

## License

Apache-2.0 ([LICENSE](LICENSE)). Third-party components:

| Component | Where | License |
| --- | --- | --- |
| Dia text encoder weights ([nari-labs/Dia-1.6B-0626](https://huggingface.co/nari-labs/Dia-1.6B-0626)) | `text_encoder.*` in the checkpoint and GGUFs | Apache-2.0 |
| [Silero VAD](https://github.com/snakers4/silero-vad) weights | `vad.*` in the GGUFs; the `silero-vad` package in Python | MIT |
| [ggml](https://github.com/ggml-org/ggml) | `ggml/ggml` submodule | MIT |
| [nlohmann/json](https://github.com/nlohmann/json) | `ggml/vendor/json.hpp` | MIT |
| [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) | downloaded at runtime for long-form alignment without anchors | Apache-2.0 |

## Citation

FuseAlign is described in:

```bibtex
@article{vaidya2026fusealign,
  title   = {FuseAlign: Forced Alignment in the Wild},
  author  = {Vaidya, Mithilesh and Bailey, Stephen and Badam, Sumukh and Bendel, Matthew and He, Xingzhe},
  journal = {arXiv preprint arXiv:2609.33650},
  year    = {2026}
}
```
