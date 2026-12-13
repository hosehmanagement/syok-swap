# H3 model A/B test, 14 Dec 2026: Original (ref2va) vs Hybrid b25 vs Hybrid b20

> **Names used in the app since 14 Dec 2026:** **Model A** = Original (ref2va), **Model B** = Hybrid b25 (hybrid-b25),
> **Model C** = Hybrid b20 (hybrid-b20). This record keeps the names the test was run under.

One short test with the same inputs for all three models. The only difference between the runs is the H3 model file.
- Clip: Mixkit 28287 (720p), seconds 0 to 6.
- Photo: `fixtures/h3/fictional_man.jpg`, a fictional AI-made face.
- Settings: 480p, seed 0, margin normal, the defaults for everything else.

The runs used `test-h3.yml` on the owner's Modal account. Lau approved them. Fix faces was not run.

| Model | Prepare run (mask check) | Job | Swap run | Swap result |
|---|---|---|---|---|
| Original (ref2va) | [49151887407](https://github.com/hosehmanagement/syok-swap/actions/runs/49151887407) | 4d292aa3be3944b3 | [49152237162](https://github.com/hosehmanagement/syok-swap/actions/runs/49152237162) | [h3_ref2va.mp4](h3_ref2va.mp4) |
| Hybrid b25 | [49151894675](https://github.com/hosehmanagement/syok-swap/actions/runs/49151894675) | aface56457ab4ac8 | [49152244895](https://github.com/hosehmanagement/syok-swap/actions/runs/49152244895) | [h3_b25.mp4](h3_b25.mp4) |
| Hybrid b20 | [49151901635](https://github.com/hosehmanagement/syok-swap/actions/runs/49151901635) | 8113a1df81a7443a | [49152252353](https://github.com/hosehmanagement/syok-swap/actions/runs/49152252353) | [h3_b20.mp4](h3_b20.mp4) |

The three mask checks are byte-identical: the mask check does not use the H3 model.

## Pictures
- **Faces:** [faces.jpg](faces.jpg). The photo next to the same face crop from each model at 0%, 25%, 50%, 75% and the last frame.
- **Whole frames:** [0%](sheet_0_0pct.jpg), [25%](sheet_1_25pct.jpg), [50%](sheet_2_50pct.jpg), [75%](sheet_3_75pct.jpg), [last](sheet_4_last.jpg). Each sheet shows the source, Original, Hybrid b25 and Hybrid b20.

![faces](faces.jpg)

## Measurements
These come from [measurements.json](measurements.json). The scripts that made them are in [tools/](tools/).

| | Original (ref2va) | Hybrid b25 | Hybrid b20 |
|---|---|---|---|
| Likeness to the photo: SFace cosine, mean over 141 frames (higher = more alike) | **0.736** | 0.712 | 0.721 |
| Likeness, worst frame | **0.639** | 0.602 | 0.591 |
| Frames where Original scores higher, paired frame by frame | – | 71% | 65% |
| Face sharpness: variance of Laplacian, same face box for all three (higher = sharper) | **340.0** | 301.6 | 304.5 |
| Background change outside the mask vs the source: mean absolute difference, 0–255 | 3.21 | 3.18 | 3.19 |
| Frame-to-frame change: mean absolute difference (lower = steadier) | 2.15 | 2.10 | 2.09 |
| Audio | silent | silent | silent |
| Swap time, from queued to finished (L40S) | 171 s | 173 s | 172 s |
| Mask-check time, from queued to finished (L4) | 118 s | 121 s | 120 s |

Reference points for reading the table:
- **Likeness baseline:** the original actor in the source clip scores 0.119 against the photo. SFace's "same person" threshold in OpenCV Zoo's sface.py is 0.363. All three swaps are clearly "the photo's person" by this measure.
- **Source face sharpness:** 575.2. The source is real 720p footage, so it is sharper than any of the 480p outputs.
- **How different the models are from each other** (mean absolute difference inside the mask): Original vs b25 is 13.8, Original vs b20 is 14.2, b25 vs b20 is 2.6. The two hybrids are nearly the same as each other, and both differ from the original.

## How it was measured
- **Likeness:** YuNet face detection (MIT licence) and SFace face embeddings (Apache-2.0), from OpenCV Zoo commit 48b10fa. The weight files' sha256 equal the repo's LFS ids. These were used only to measure this test; nothing in Syok Swap uses them. The OpenCV Zoo README does not say which dataset SFace was trained on or under what terms. InsightFace was not used because its licence is non-commercial.
- **Background:** the area the swap may redraw comes from the mask-check video, widened by 12 px to be safe. That area covers 41% of the picture. Everything outside it was compared with the source frames scaled to 864x480. The background is a plain green screen, so this check is weak. About 3/255 is codec-level noise and is the same for all three.
- **Audio:** the Mixkit clip has no sound. The engine adds a silent track, and all three outputs come out silent. **The "better sound" claim could not be tested** with this clip.

## Cost (an estimate: the Modal bill was not read)
Calculation: the time from queued to finished, times Modal's list prices (pricing page read 14 Dec 2026). The GPU is L4 $0.000206/s or L40S $0.000553/s, and memory is $0.00000222 per GiB per second for the reserved 32 GiB (check) or 64 GiB (swap).
- **Each mask check:** about $0.03.
- **Each swap:** about $0.12.
- **All three models:** about **$0.45**. Allow up to about $0.70 if Modal also billed the 60 s each GPU stays on before it shuts down.

This is below the $1.05 estimate given before the test. The mask checks took about 2 minutes each, not the 17-minute cold start measured on 21 Nov.

## What a person sees (by eye)
- **All three:** the same person as the photo, with the same pose, motion and framing. Clothing is a black T-shirt (from the photo), and the background is unchanged.
- **Original (ref2va):** slightly crisper face, with clearer skin and eye detail. At the last frame the expression differs: a closed-mouth smile with the fist held higher. That is a different take of the same motion, not an error.
- **Hybrid b25 and Hybrid b20:** almost identical to each other. The face is a little softer and smoother than the original, and the jaw and face shape are very close to the photo. I saw no new artefacts, such as warped hands, flicker or colour shifts, in either.
- **Differences in general:** small. Without the labels, the three would be hard to tell apart at normal viewing size.

## Recommendation
**Keep Original (ref2va) as the default.** In this test the hybrids did not beat it:
- The original scored slightly higher for likeness (+0.024 over b25, +0.015 over b20) and sharpness (340 vs about 302).
- The hybrids were not visibly better.
- Sound could not be compared.

Keep both hybrids selectable: they work, cost the same and take the same time. If a hybrid is kept for later tests, keep b20; it was marginally closer to the photo than b25. Removing the hybrids would free about 42 GB of Volume space, which is within Modal's free 1 TiB.

Limits of this result:
- One clip, one fictional face, 480p, seed 0, and a plain green-screen background.
- No real sound in the source.
- The likeness model is a small open one, and the frames are correlated, so the small gaps may not hold on other clips.
- The hybrids' "better picture and sound" is the model author's claim. A test with a real soundtrack, a busier background and 720p or higher would show it better.
