# Vision codec v4 — applied-math notes

**Status:** active  
**Problem:** v3 beat intra JPEG, but the RD curve inverted at fine `qstep` and I-frames wasted the ±127 alphabet.  
**Claim:** spatial intra + skip of all-zero 8×8 blocks + clip-safe quantization restore a monotone RD trade and drop countable bpp.

Related: [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md), [TRUE_RATE_APPLIED_MATH.md](TRUE_RATE_APPLIED_MATH.md)

---

## System (plain language)

A camera on a robot sees almost the same picture from one moment to the next. The device should send a first picture, then mostly send what changed. v3 already did that, with two hidden failures. The first picture was predicted from flat grey, so its transform coefficients were huge and the codec chopped them to fit in one byte — finer quality settings made the first picture *worse*. Later pictures were often copies of the previous rebuild, but the codec still wrote sixty-four “nothing changed” numbers per 8×8 patch.

---

## Inventory

| Entity | Role |
|--------|------|
| RGB frame `x_t` | Camera sample |
| Previous reconstruction `x̂_{t-1}` | Temporal predictor for P-frames |
| Spatial neighbors | Left column / above row already rebuilt on I-frames |
| 8×8 residual block | Transform unit |
| Quantized symbols `q ∈ {-127..127}` | What the alphabet can store |
| Skip bit | 1 if the block quantizes to all zeros |
| rANS payload | Countable wire bytes |

### Measurable quantities

| Quantity | Units |
|----------|-------|
| `qstep` | DCT coefficient step |
| bpp | bits / pixel |
| PSNR | dB |
| `zero_frac` | fraction of quantized coeffs equal to 0 |
| `skip_frac` | fraction of 8×8 blocks omitted |
| peak `|rint(coef/q)|` | dimensionless alphabet load |

### Constraints

- **Hard:** decoder rebuilds from payload + previous reconstruction only.
- **Hard:** `|q| ≤ 127` or the symbol map saturates.
- **Hard:** rate claims use payload bytes, never an entropy proxy.
- **Soft:** keep v1–v3 payloads decodable.

---

## Representations

```
I-frame: spatial neighbors → residual → DCT → quant → skip map + rANS
P-frame: previous recon    → residual → DCT → quant → skip map + rANS
```

Hand example on the CI clip (`8×72×96`, proof downsample):

| Point | v3 bpp | v3 PSNR | v4 bpp | v4 PSNR | v3 I-frame PSNR | v4 I-frame PSNR |
|-------|--------|---------|--------|---------|-----------------|-----------------|
| q=2 | 0.652 | 36.57 | 0.545 | 46.90 | 14.80 | 47.98 |
| q=8 | 0.333 | 42.47 | 0.268 | 42.35 | 43.09 | 43.09 |

v3 PSNR *rose* as `qstep` went from 2 to 8. That is the alphabet-clip invariant breaking, not a coding gain.

---

## Candidate invariants

| Kind | Statement | Break attempt |
|------|-----------|---------------|
| Bounded | `q ∈ [-127, 127]` after quant | Fine qstep on a grey-predicted I-frame: peak `|q|` hit 508 at q=2 |
| Monotone (desired) | Smaller `qstep` must not *reduce* PSNR | v3 violated this on the published proof clip |
| Structural | Skip is licensed only when the quantized block is exactly zero | Decoder writes a zero residual; closed loop stays synced |
| Exchange | Bits leave a skipped block and reappear as one skip flag | If skip is sent *and* 64 zeros, the exchange is fake |

**Failed guess:** “uniform `rint` is deadzone enough; I-frames can start from grey.”  
**What it revealed:** grey is a terrible I-frame predictor, so DC/AC energy saturates the byte alphabet. Spatial neighbors restore the invariant without widening the alphabet.

**Failed guess:** “integer motion search is the next rate lever on this fixture.”  
**What it revealed:** global SAD gain is ~0 on consecutive proof frames; skip + intra dominate. Motion stays a later axis for faster pans.

**Failed guess:** “split Y/chroma PMFs always reduce payload.”  
**What it revealed:** entropy drops slightly, but a second 512-byte table costs more than it saves on these clip sizes.

---

## Symmetries

- **Translation in time (approx.):** P-frames depend on `x_t - x̂_{t-1}`, not wall-clock.
- **Raster causality:** I-frame pixels may depend only on already-rebuilt left/above samples. That is a description constraint, not a visual preference.
- **Alphabet description:** the number 127 is an artifact of `uint8` packing (`q+127`). The codec must not let residual energy leak past that artifact.

---

## Dimensionless groups

- Alphabet load `α = max |rint(coef / q)| / 127`. Require `α ≤ 1`. Clip-safe mode raises `qstep` only when `α > 1`.
- Skip density `s = skipped_blocks / blocks`. Rate falls as `s` rises if skip-map overhead stays smaller than the omitted symbols.
- RD pair `(bpp, PSNR)` remains the operating point.

Limiting cases:

- Stationary scene → P-frame `s → 1`, residual rate → skip map + headers.
- Scene cut → intra path; spatial prediction still beats grey.
- `qstep → 0` → `α` grows; without clip-safe / intra, PSNR collapses.

---

## State variables

Codec Markov state is still `(x̂_{t-1}, payload_t)`. I-frames set `x̂_{t-1}` absent and switch the predictor to spatial neighbors. Skip maps are part of the payload, not hidden decoder state.

---

## Domain of validity

- Fixture / correlated sensor video with slow change.
- Small frames where a 512-byte PMF dominates one-frame live payloads; skip still helps multi-frame clip bpp.
- Fast integer-pixel pans: skip still works; motion compensation is not in v4.
- Neural multimodal path is unchanged; v4 is the image-only vision codec.

---

## Next axes (not this pass)

1. Block motion compensation once pan speed exceeds ~1 px/frame.
2. Compact PMF tables so one-frame live packets are not header-dominated.
3. Neural hyperprior / context model once a checkpoint is on the RD eval path.
