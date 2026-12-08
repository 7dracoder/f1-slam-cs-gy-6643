# F1 SLAM (CS-GY 6643, Fall 26) — work log and code

Kaggle: [f-1-slam-cs-gy-6643-fall26](https://www.kaggle.com/competitions/f-1-slam-cs-gy-6643-fall26).
Best public score: **0.91927** (`sub_A14.csv`, = `submission.csv`). Leader at the time: 0.94154.

This repo holds all code, logs, results and submissions. The dataset is NOT included (see below).
Big derived files (>= 100 MB) are in Google Drive (section "Big files"). Some outputs only live on the Modal volume `f1data`.

## Task and scoring

Each test clip is 5-15 s of F1 onboard video (1920x1080, 50 fps). Predict:
- `track` (23 circuits, 10%, also a gate: wrong track = 0),
- `fraction_start` (25%: `max(0, 1 - e/100 m)`) and the span `fraction_end - fraction_start` (15%: `max(0, 1 - e/60 m)`),
- six path points at 25..75% of the clip time (50%: RMSE after a similarity fit / max(path length, 5 m), `max(0, 1 - e/0.2)`).

Three circuits (Dutch, Miami, São Paulo) have no training clips: about 32% of test clips.
`metric.py` is an exact copy of the metric. A straight-line probe submission confirmed it (`probe_design.py`).

## Live leaderboard history (public score)

| file | date (UTC) | public | what changed |
|---|---|---|---|
| submission.csv (baseline) | 12-07 03:30 | 0.01974 | sample |
| sub_v1.csv | 12-07 04:54 | 0.77660 | DINOv2 kNN + speed-profile fit |
| sub_f2.csv | 12-07 06:57 | 0.83137 | kNN q>=0.6 + VO map match else |
| sub_f1.csv | 12-07 06:58 | 0.82592 | VO refine + unseen if cost lower |
| sub_p1.csv | 12-07 07:04 | 0.85440 | label propagation 3 iters |
| sub_p2.csv | 12-07 07:07 | 0.85161 | propagation 8 iters |
| sub_p3.csv | 12-07 07:13 | 0.83902 | propagation lock + 0.75 VO path blend |
| sub_c1p.csv | 12-07 07:16 | 0.86373 | cluster-level unseen track + locked propagation |
| sub_r1.csv | 12-07 07:40 | 0.86278 | c1p + local VO refine |
| sub_br1.csv | 12-07 08:30 | 0.86336 | fine-tuned VO |
| sub_h3w.csv | 12-08 00:00 | 0.89033 | e2/e3 hybrid, unseen detect |
| sub_u3w.csv | 12-08 00:04 | 0.88922 | second-round VO + unseen rematch |
| sub_calibrated_fusion.csv (user) | 12-08 00:10 | 0.89113 | circuit-CV VO calibration, retrieval fit |
| sub_place_telemetry.csv (user) | 12-08 00:20 | 0.88989 | place model + telemetry paths |
| sub_optical_flow_fusion.csv (user) | 12-08 00:31 | 0.89183 | optical flow + span calibration |
| probe_line.csv | 12-08 01:14 | 0.73221 | metric probe (straight path) |
| sub_A1.csv | 12-08 04:37 | 0.90634 | audio speed + consensus placement (unseen), line fit (seen) |
| sub_A11.csv | 12-08 15:27 | 0.91544 | 6-model audio, per-car audio calibration, pseudo-labels, knn3/4/5, dispute fix, heading fusion |
| **sub_A14.csv** | 12-08 19:41 | **0.91927** | learned map matcher (unseen), per-circuit audio weight, flow blend redone |

Not submitted: `sub_A15.csv` = A14 + same-lap sister transfer (predicted +0.0025).

## Pipeline (how A14 is made)

1. **Frames** (`modal/extract.py`): byte-range reads from the HF tar, ffmpeg every 5th frame (10 fps), 384x216 JPEGs -> volume `frames/`.
2. **Embeddings**: `modal/embed.py` (DINOv2-B full frame, `emb/`), `modal/embed2.py` (top crop without the car, `emb2/`), place models fine-tuned with CosFace over 25 m bins: `modal/placerec.py` (`emb3/`, sim holdout excluded), `placerec2.py` (`emb4/`, all train), `placerec3.py` (`emb5/`, stronger crop augmentation).
3. **kNN** (`modal/knn*.py`): per-frame top-32 train neighbours (`knn*_v1.npz`: val->train, `*_vv.npz`: val->val, `*_sim*.npz`: 1500-clip holdout sims).
4. **Visual odometry** (`modal/vo.py`, `vo2.py`, `vo_tta.py`): ResNet34 on frame pairs -> per-step dx, dy, dyaw (`vo_*.npy`).
5. **Engine audio** (`modal/audio_extract.py`, `audio_speed.py`): 96-band log spectra at 50 Hz -> dilated 1D CNN -> speed. It works on unseen circuits (VO scale is off 0.86-1.03 there, audio is off by about 1%). A 6-model average is used, with per-car calibration (`aud_carcal.py`).
6. **Hybrid motion** (`hybrid_motion*.py`, `circ_w.py`): VO yaw + audio distance, with a per-circuit audio weight.
7. **Seen circuits** (`lfit.py`, `lfit_val2.py`): robust line fit of kNN neighbour positions vs distance -> start, scale, end. Plus a pseudo-label round (confident val clips become DB entries via val->val kNN), `dispute_merge.py` (heading check), `ens_seen.py` (0.2 blend with the flow file), and `fuse_heading_val.py` (heading fusion for cars rare in train).
8. **Unseen circuits** (`val_unseen.py`, `consensus.py`, `unseen_graph.py`): per-clip map heading-match cost curves, the learned map matcher (`modal/learnmatch.py`), and the map speed prior (`speedmap.py`). Consensus over val->val frame links, a refine step, gross-error fix, a pseudo round, component-level circuit relabel, and a VO path blend of 0.2.
9. **Write** (`write_sub.py` / in-script): 10440 rows, checked.

### Rebuild order for A14 (after frames, embeddings, kNN, VO and audio exist)

```
python avgdict.py aud6_val.npy aud_full_e80_s{0,1,2}_val.npy aud_all_tm_s{0,1,2}_val.npy
python aud_carcal.py aud6_val.npy aud6_val_carcal.npy
python hybrid_motion2.py vo_validation.npy hyb9_val_u.npy 1.0 1.0 9 aud6_val_carcal.npy
FIX=25 LAM=0.01 LMC=lm_none_ens8.npy LMB=0.005 LMS=-6 AUD=aud6_val_carcal.npy \
  python val_unseen.py sub_optical_flow_fusion.csv hyb9_val_u.npy sub_A12u.csv
python circ_w.py hyb11_val_s.npy
# A14base = flow seen rows + A12u unseen rows (see final_report.md)
PRIOR=100 VOV=hyb11_val_s.npy AUD=aud6_val_carcal.npy R=1 Q=0.9 python lfit_val2.py A14base.csv A14g.csv 0.3
PRIOR=100 GATE=1e9 ... python lfit_val2.py A14base.csv A14ng.csv 0.3
python dispute_merge.py A14g.csv A14ng.csv sub_optical_flow_fusion.csv hyb11_val_s.npy A14d.csv
python ens_seen.py A14d.csv sub_optical_flow_fusion.csv A14e.csv 0.2
python fuse_heading_val.py A14e.csv hyb11_val_s.npy sub_A14.csv 5
```
The intermediate files are under `t9/cho/`, `t9/lm/` and `t9/ls/`, or in Drive. Paths in scripts point to `/Volumes/T9/f1-work/...`; change them to your copy.

## Honest validation sims

- `simrun.py`: 1500 random train clips held out (optimistic).
- Lap-honest (`lfit_sim2.py NOSAME=1`): also removes same-lap sister clips from the DB (`samelap.py`).
- Car-held-out (`carsim.py`): car clusters 18/7/0 (`carclust.py`) held out of the DB. 62% of val seen clips are cars rare in train.
- Circuit-held-out CHO (`cho_eval3.py`): British/Canadian/Hungarian/Spanish removed from VO, audio and kNN training. This stands in for the unseen circuits.
Sims ran within about 0.001-0.002 of live gains (A11 predicted +0.0101, live +0.0091; A14 predicted +0.002, live +0.0038).

## Findings

- The path score is near its label-noise ceiling: label x,y come from about 4 Hz position knots. With true start/end and perfect speed, path is only about 0.937 (`pathloss.py`).
- Audio speed is circuit-invariant. VO speed and yaw are not (VO compresses fast steps on new circuits).
- The val seen domain shift comes from cars rare in train, which have about 2x the retrieval error.
- Same-lap sisters: clips cut from one lap share one audio waveform (r 0.998 vs < 0.82) and one label stream. 1069 val seen clips have a train sister (`modal/audio_match.py`, `sisfix.py`). Sim: clip score 0.939 -> 0.963.

## Dead ends (measured, no gain)

RAFT flow yaw/speed, flow-feature VO, road-crop VO, raceline heading model, place-model self-training, crop-shift TTA, a clip-level sequence model for seen circuits (`modal/learnseen*.py`), 2-3 pseudo rounds, per-car yaw scaling, per-circuit path and span tuning, lap-graph chaining, val-val sister averaging, half-clip end placement.

## Next ideas

- Fully train the per-frame place classifier (`modal/learnseen2.py`; the 4-minute run reached 30 m per frame).
- Find more val sister pairs (sim recall 73%), with candidates from more embeddings.
- Unseen start: about 7 m median error remains, from the racing line vs the map centreline.

## Dataset (not included)

`train.csv`, `train_telemetry.csv` (and `tel10.npy`), `sample_submission.csv`, `tracks/*.csv`, `*.mp4`, and raw frames. Get them from the Kaggle page (the dataset link is in the competition zip).

## Modal volume `f1data` (only there)

`frames/` (10 fps JPEGs), `emb/ emb2/ emb3/ emb4/ emb5/ emb5s3/ emb_self_*` (per-frame embeddings), `audio/ audio2/` (spectra), `raft/`, `flow/ flow_all/`, model weights (`vo_r34*.pt`, `vo2.pt`, `vo_road.pt`, `place*.pt`, `pair.pt`, `aud_*.pt`), audio/VO predictions for train/CHO/lap sims, `lm/` and `ls/` outputs. Only small parts of these are on T9 and in this repo or Drive.

## Big files (Google Drive)

Folder: **`F1-SLAM-CS-GY-6643-artifacts`** — [open in Google Drive](https://drive.google.com/drive/folders/15BOtvMmJkLE5ZiQxupq-fllpiF9CBGGl).
`MANIFEST.txt` there lists the size and md5 of each file (19 files, 5.5 GB). Rebuild emb2: `cat t9__emb2_val.tar.part_a* | tar -xf -`.

| file | size | what |
|---|---|---|
| t9__emb2_val.tar.part_aa + part_ab | 1992 MB + 780 MB | `cat` the parts then untar: emb2 per-frame embeddings of all val clips |
| f1__knn_v1.npz / t9__knn1_v1.npz | 203 MB each | emb2 / emb v1 kNN, val->train (+ holdout) |
| f1__knn_vv.npz / t9__knn1_vv.npz / t9__knn3_vv.npz | 175 MB each | val->val kNN (emb2 / emb / place model) |
| t9__knn3_v1.npz, t9__knn4_v1.npz, t9__knn5_v1.npz | 203 MB each | place-model kNN (placerec, placerec2, placerec3) |
| t9__knn5s3_v1.npz, t9__knn5t_v1.npz | 176 / 203 MB | crop-shift TTA kNN (dead end) |
| t9__cho__knn_car.npz, t9__cho__knn2_car.npz | 132 MB each | car-held-out sim kNN (emb, emb2) |
| t9__cho__knn_self_base.npz, t9__cho__knn_self_pseudo.npz | 132 MB each | self-training test kNN |
| t9__experiments__place-val-scores.npy | 322 MB | user's place-head scores for val |
| t9__flow__train_all.npy, t9__flow__validation.npy | 187 / 126 MB | LK optical-flow features (train, val) |
