# Step 1: data

Two OzFish sources (AIMS, DOI 10.25845/5e28f062c5097, CC BY 3.0 AU). Neither is in git.

| | what | where | used by |
|---|---|---|---|
| frames | annotated stills + `frame_metadata.csv` (one row per fish box: file, box, family, genus, species) | `training.img_dir` in `config.yaml`; the CSV is at the repo root | classifier training (`_4_classifier`), the taxonomy for every step |
| clips | 10,313 short videos around annotated frames, supplied by AIMS on request | `data/results/<station>/` | detector frames (`_2_detector`), tracker labels (`_3_tracker`), end-to-end test (`_5_end_to_end`) |

The AIMS clips are private: never publish them or commit them.

## Clip format

`<station>.<ext>.<start>.mp4`, e.g. `A000001_L.avi.12838.mp4`: 120 frames, 25 fps, 1920x1080,
MJPEG. The filename number is the window start and the annotated frame is **start + 60**, the
centre (true for all 10,313). Half the clips hold more than one annotated frame.

Open them with `cv2.VideoCapture(path, cv2.CAP_FFMPEG)`. Without the FFMPEG backend, Windows
picks MSMF, which fails on MJPEG without an error (`isOpened()` is False).

## Quality notes

- 12 clips are truncated and do not decode; they are listed in `manifests/bad_clips.txt`
  and flagged `ok=0` in the index.
- 2.4% of the CSV boxes fall partly outside the 1920x1080 frame. The context cropper clamps them.
- Stereo `_L` and `_R` cameras were sampled at different moments, so their clips do not overlap.
  The classifier split still keeps a whole deployment (both cameras) on one side.

## Built here

```bash
python scripts/_1_data/build_clip_index.py     # -> manifests/clip_index.csv
```

`manifests/clip_index.csv` has one row per clip: station, clip, start, center, n_label_frames,
label_offsets, n_boxes, species, ok. 
