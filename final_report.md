# F1 SLAM round 2: interim report (work continues)

Status at 2026-12-08 08:37 UTC. The work is still running. The goal of 0.95 is not reached yet.

## Live scores (Kaggle public LB, read from `kaggle competitions submissions`)

| file | public | note |
|---|---|---|
| sub_A1.csv | **0.90634** | best. Audio speed + consensus on unseen circuits, line fit on seen |
| sub_optical_flow_fusion.csv (user) | 0.89183 | previous best |
| probe_line.csv | 0.73221 | metric probe: straight-line path |
| sub_h3w.csv | 0.89033 | previous worker |

The best file is copied to `f1/submission.csv` and `~/f1-slam/submission.csv`. The old files are backed up on T9.

## What worked

- Engine audio in the mp4s gives speed that works on new circuits. VO speed is off by 0.86 to 1.03 per held-out circuit. Audio is off by about 1%.
- On a held-out-circuit sim (4 circuits, VO retrained without them), unseen clips went from 0.788 to 0.906.
- A clip-level line fit (kNN positions vs distance) helps seen start and span.

## What limits the score

- Val seen clips are out of domain compared with train. Retrieval error is about 1.6x the sim error, and VO is worse.
- Unseen start positions rely on heading matching, with a median error of about 8 m.
- The probe confirmed that `metric.py` matches the Kaggle metric.

## Update 2026-12-08 12:40 UTC

- Val is split partly by car. Car clusters (per-clip DINOv2 mean minus the circuit mean, `carclust.py`) show that 62% of val seen clips are cars that are rare in train. Those clips have about 2x the retrieval and odometry error (`span_proxy.py CARS=1`). This explains most of the gap between sim and live.
- Retrained the place models (placerec2, and placerec3 with crop/zoom/rotation augmentation). They give only small gains on the val stand-in: span stand-in 11.2 -> 10.9 with knn3+4+5.
- Things that did not help in sim: val-to-val link repair (seen and cross-car), per-car yaw scaling, a map speed-shape prior beyond +0.002, finer audio spectra.
- Per-clip audio-model spread flags bad audio (Monaco, Las Vegas). A fixed 0.85 audio blend is still best on the val stand-in.
- Candidate A4 (A3 plus knn3/4/5 retrieval) is predicted at about +0.005 to +0.007 over A1. That is below the +0.01 bar, so it was not submitted.

## Update 2026-12-08 13:30 UTC: transductive pseudo-labels

- Car-held-out sim (`carsim.py`): all 3806 train clips of car clusters 18/7/0 are queries, and the DB excludes those cars. Untrained embeddings are used, so retrieval has never seen these cars. Same-lap sister clips are excluded as pseudo sources.
  - Round 0 (train DB only): start 0.934, span 0.868.
  - Round 1 (confident clips, top 90% by fit residual, added as pseudo-labelled DB entries through val-val kNN): start 0.946, span 0.892. This is +0.0065 clip score for unfamiliar cars. A second round adds nothing.
- On val (`lfit_val2.py`), sister clips are found without telemetry: linked clip pairs with identical audio-speed traces (4158 pairs) are excluded from voting for each other.
- Car-masked raw embedding (emb2, top crop) beats the full-frame one on held-out cars (start 0.934 vs 0.895). The pipeline already used emb2: the files named knn_v1/knn_vv are emb2.
- Crop-shift TTA: a crop 3% lower raises similarity for unfamiliar cars (0.917 -> 0.925), but the val span stand-in does not improve (13.7 -> 13.8). Dropped.
- Candidate `sub_A5.csv` = A3 unseen + A4 retrieval (knn3/4/5) + one pseudo-label round. Predicted gain over A1 is about +0.008 (unseen +0.003, seen retrieval/audio +0.002, pseudo-labels +0.003). That is below the +0.01 bar, so it is not submitted.

## Update 2026-12-08 ~19:00 UTC

- Pseudo-label rounds 2-3: no gain (carsim seen 0.9461 -> 0.9456; CHO unseen 0.8879 -> 0.8882).
- Pseudo round for unseen circuits (`cho_pseudo2.py`, in `val_unseen.py`): CHO start 0.880 -> 0.888, span 0.820 -> 0.838.
- Place-model self-training on pseudo-labelled frames (`modal/place_self.py`, car-held-out sim): no gain over the same model without them (start 0.9561 vs 0.9561). The test also showed that a place model trained without the held-out cars already does well on them (start 0.956, span 0.921). So my emb2-based pseudo-label gain overstated what the pipeline gains, since the pipeline already uses trained place models.
- The real issue for unfamiliar cars is audio scale: retrieval spans show their audio distance 1.1-2.2% too long. A per-car calibration (`aud_carcal.py`, cars rare in train only) cuts the val distance error of those cars by 10% on held-out halves of the clips. Train-like cars are unchanged.
- Gate fix: 190 seen clips where lfit and the old base differed by >40 m kept the old value. On the sim lfit wins such disputes (8 m vs 41 m). Heading cost favours lfit in 76% of them, and `dispute_merge.py` switches those 145.
- Candidate `sub_A8.csv` is predicted at about +0.009 over A1 (unseen pipeline +0.0045, audio calibration +0.001, seen retrieval +0.0012, pseudo +0.0003, gate fix +0.002). That is still below the +0.01 bar, so it is not submitted. Uncertainty is about ±0.005.
- Modal billed cost $0.00. All Modal apps are stopped.

## LIVE 2026-12-08 15:27 UTC: sub_A11.csv = 0.91544 (new best)

- The gain over A1 (0.90634) is +0.0091. The predicted gain was +0.0101 ± 0.005, so the sims are calibrated to about 0.001.
- `sub_A11.csv` is copied to `f1/submission.csv` and `~/f1-slam/submission.csv`. The A1 versions are backed up on T9 (`local-artifacts/*A1_backup.csv`).
- A11 = A1 plus: 6-model audio average, per-car audio calibration, unseen pseudo round, knn3/4/5 retrieval, seen pseudo round, scale prior 100, dispute fix (145 clips), 0.2 blend with the flow file, and heading fusion for rare cars.

## After A11 (2026-12-08 ~17:00 UTC): remaining levers measured

| lever | sim effect |
|---|---|
| adaptive VO/map path blend, unseen | 0.9278 vs fixed 0.9285: none |
| racing-line heading model (curvature -> heading offset) | R2 0.004 on held-out circuits: none |
| audio2 model in the audio ensemble | unseen 0.9064 -> 0.9067 |
| speed-dependent start shift (VO yaw lag) | unseen 0.9064 -> 0.9067 |
| emb2 vs v1 link variants blended | none (correlated) |
| blend with the user's unseen sims | helps on their sim, but their sim's VO saw those circuits (leak), and live A1 showed my unseen beats theirs |
| local path fits, seen | +0.0005 seen |
| ORACLE yaw, unseen (upper bound) | 0.9064 -> 0.9148 (start median still 6.9 m: map centreline vs racing line) |

Ceiling of this approach on the sims is about 0.947 seen and 0.915 unseen, about 0.937 overall, or roughly 0.93 live. The remaining gap to it is about 0.015, spread over many items of 0.001 or less.

## Learned map matcher (2026-12-08 17:00 UTC)

- `modal/learnmatch.py`: two 1D CNNs (clip: yaw + speed on a 2 m distance grid; map: centreline curvature). The start score is their cross-correlation (a learned matched filter). It is trained with soft-target CE over all start positions on train telemetry with VO-like corruption, with circuits held out.
- CHO (real VO yaw + audio distance), per-clip start without consensus: heading cost 0.850, LM 0.857, combined 0.864 (12-seed ensemble, 600 steps). Longer training overfits the synthetic noise (8000 steps: 0.828). v2 (map speed channel + model selection on held-in circuits) is worse on real VO (0.837). Mixing in real ho1 VO does not help.
- In the full unseen pipeline (consensus): 0.9064 -> 0.9095. With the pseudo round on top, the expected overall gain is about +0.001.
- `sub_A12.csv` = A11 seen rows + LM-augmented unseen rows. Predicted +0.001 over A11, so not submitted.
- Modal credit used so far: ~$105.6 of ~$128. Billed $0.

## Incident (found and fixed 2026-12-08 17:10 UTC)

`~/f1-slam/submission.csv` was a symlink to the user's `experiments/sub_optical_flow_fusion.csv`. My "copy best to ~/f1-slam/submission.csv" steps (A1 at 04:38 UTC, A11 at 15:28 UTC) therefore overwrote the user's file.
- Restored it byte-exact from the backup taken before the first copy (`local-artifacts/f1slam_submission_prev_backup.csv`, md5 d398ba20...).
- `~/f1-slam/submission.csv` is now a regular file holding A11.
- Effect on my work: the "blend with the user's flow file" and dispute steps after 04:38 used A1 content instead of the user's file. The live A11 score is unaffected as a measurement.
- `sub_A14.csv` redoes those steps against the restored file, plus the LM unseen rows and per-circuit audio weights. Predicted about +0.002 over A11, so not submitted.

## Seen-circuit clip sequence model (2026-12-08 17:35 UTC)

- v1 (`modal/learnseen.py`): clip-level transformer on emb2 frames + speed. Start = bin classification (+ offset), span head. The span head works (car-held-out span 0.889, about audio level). The start head did not learn (start error median > 1 km): CE over 10k bins from one pooled token, with label smoothing leaking mass onto masked bins.
- v2 (`modal/learnseen2.py`): every frame classifies its own 10 m bin with clip context (transformer), and start = confidence-weighted median of (pos_i - d_i). After 7k steps (4 min): per-frame median error 29-33 m. Clip start: lap-honest 0.755, car-held-out 0.781, versus lfit+kNN at 0.937 / 0.948. A learned place classifier needs hours of training (our place models took 3 h) and would mostly duplicate place model + kNN + line fit. Not pursued further.
- Credits used ~$106 of ~$128. Billed $0.

## LIVE: sub_A14.csv = 0.91927 (submitted by the user, 2026-12-08 19:41 UTC). Now the best.

Copied to `f1/submission.csv` and `~/f1-slam/submission.csv` (realpath checked: regular files).

## Same-lap sisters (2026-12-08 21-23 UTC)

- One lap's engine audio is one waveform. Clip pairs cut from the same lap correlate at r 0.998 on audio band energies; other laps stay below 0.82 (`modal/audio_match.py`). The audio lag gives the time offset to ±10 ms.
- 1069 val seen clips have an audio-verified train sister. Its telemetry gives the exact label stream over the overlap (`sisfix.py`).
- Sim on 771 holdout clips with found sisters: clip score 0.939 -> 0.963 (full coverage 0.99). On val, 9% are fully covered and the mean coverage is 72%. Predicted gain +0.0024 -> `sub_A15.csv`. Not submitted (bar +0.01).
- No gain: chaining through the lap graph (`lapgraph.py`), val-val sister averaging, exact sister offsets in the unseen consensus (CHO +0.0003), per-circuit path weight and span prior on seen circuits.
- Modal credits are nearly used up. One transient summary read showed billed $0.38; later reads show $0.00. All apps are stopped, and the work is CPU-only from here.

## Next

- Place-recognition model retrained on all train (`modal/placerec2.py`, running), then kNN for val.
- `sub_A3.csv` is built. It is predicted at only about +0.006, so it was not submitted.
