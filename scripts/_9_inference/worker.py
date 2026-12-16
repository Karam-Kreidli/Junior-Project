"""
BioReef.ai — dashboard worker
=============================
Runs on the GPU VM. Polls Supabase for videos the dashboard uploaded, runs the
pipeline on each (process_video from run_video.py) and writes the results
back. All traffic is outbound from the VM, so it needs no open port.

    dashboard upload -> datasets row -> trigger queues a `runs` row (pending)
    worker: claim_run -> download -> process_video -> upload annotated mp4 + annotations zip
            -> finish_run   (the zip sits next to the mp4: <annotated>.mp4 -> <annotated>_annotations.zip)

Env:
    SUPABASE_URL           https://<ref>.supabase.co
    SUPABASE_SERVICE_KEY   secret key (sb_secret_...) or legacy service_role JWT
                           (Project Settings -> API Keys). Never ship it
                           to the frontend: it bypasses row-level security.

Usage (in tmux, conda env bioreef_deploy, from the repo root):
    python scripts/_9_inference/worker.py
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.parse
import urllib.request
from dataclasses import asdict, replace

from run_video import REPO, process_video          # also puts the repo root on sys.path
from bioreef._9_inference_pipeline.models import load_models
from bioreef.config import InferenceConfig

URL = os.environ["SUPABASE_URL"].rstrip("/")
KEY = os.environ["SUPABASE_SERVICE_KEY"]
BUCKET = "datasets"
POLL_SECONDS = 5
GUEST_DAYS = 7          # guest accounts (and their videos) are deleted after this


def call(method, path, body=None, headers=None, raw=False):
    """One Supabase REST call. `body` is JSON unless bytes."""
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    h = {"apikey": KEY, "Content-Type": "application/json"}
    if KEY.startswith("eyJ"):       # legacy JWT service_role key; new sb_secret_ keys go in apikey only
        h["Authorization"] = f"Bearer {KEY}"
    h.update(headers or {})
    req = urllib.request.Request(URL + path, data=data, method=method, headers=h)
    if raw:                         # caller streams and closes it
        return urllib.request.urlopen(req, timeout=600)
    with urllib.request.urlopen(req, timeout=600) as r:
        text = r.read().decode()
        return json.loads(text) if text else None


def set_run(run_id, **fields):
    call("PATCH", f"/rest/v1/runs?id=eq.{run_id}", fields, {"Prefer": "return=minimal"})


def download(storage_path, dest):
    r = call("GET", f"/storage/v1/object/{BUCKET}/{urllib.parse.quote(storage_path)}", raw=True)
    with r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def upload(src, storage_path, content_type="video/mp4"):
    with open(src, "rb") as f:
        call("POST", f"/storage/v1/object/{BUCKET}/{urllib.parse.quote(storage_path)}", f.read(),
             {"Content-Type": content_type, "x-upsert": "true"})


def cleanup_guests():
    """Delete guest accounts older than GUEST_DAYS: their storage files first (SQL can't),
    then the user, which cascades to profiles, datasets and results."""
    for g in call("POST", "/rest/v1/rpc/expired_guests", {"p_days": GUEST_DAYS}) or []:
        if g["paths"]:
            call("DELETE", f"/storage/v1/object/{BUCKET}", {"prefixes": g["paths"]})
        call("DELETE", f"/auth/v1/admin/users/{g['user_id']}")
        print(f"  deleted guest {g['user_id']} ({len(g['paths'])} files)", flush=True)


def git_version():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       cwd=os.path.dirname(__file__)).strip()
    except Exception:
        return "unknown"


def result_payload(summary, verdicts, tracks, annotated_path, cfg):
    spans = {t["track_id"]: (t["frames"][0][0], t["frames"][-1][0]) for t in tracks if t["frames"]}
    fish = [{**{k: v[k] for k in ("track_id", "level", "name", "confidence", "n_frames")},
             "first_frame": spans.get(v["track_id"], (None, None))[0],
             "last_frame": spans.get(v["track_id"], (None, None))[1]} for v in verdicts]
    counts = [{"species": s, "maxn": n, "maxn_frame": summary["maxn_frame"].get(s)}
              for s, n in summary["maxn"].items()]
    keep = ("detector_ckpt", "conf_threshold", "classify_every", "classifier_ckpt", "logit_tau", "detector_size",
            "track_thresh", "iou_threshold", "max_age", "min_hits", "fast_inference")
    return {"fish": fish, "counts": counts, "annotated_path": annotated_path,
            "model_version": git_version(),
            "config": {k: v for k, v in asdict(cfg).items() if k in keep},
            "frames": summary["frames"], "fish_tracked": summary["fish_tracked"],
            "richness": summary["richness"], "shannon": summary["shannon"],
            "simpson": summary["simpson"]}


def handle(job, models, cfg):
    run_id = job["run_id"]
    print(f"[{time.strftime('%H:%M:%S')}] run {run_id}: {job['storage_path']}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        video = os.path.join(tmp, os.path.basename(job["storage_path"]))
        download(job["storage_path"], video)
        last = [0.0]

        def progress(frac):          # at most one DB write every 5 s
            if time.time() - last[0] > 5:
                last[0] = time.time()
                set_run(run_id, progress=round(frac, 3))

        summary, verdicts, tracks, rendered, tracks_zip = process_video(
            video, os.path.join(tmp, "out"), models, cfg, progress=progress)
        set_run(run_id, progress=0.95)
        annotated_path = f"{job['user_id']}/{job['dataset_id']}_{run_id}.mp4"
        upload(rendered, annotated_path)            # already H.264 (run_video.open_h264_writer)
        upload(tracks_zip, annotated_path[:-4] + "_annotations.zip", "application/zip")
        call("POST", "/rest/v1/rpc/finish_run",
             {"p_run": run_id, "p_result": result_payload(summary, verdicts, tracks, annotated_path, cfg)})
    print(f"  done: {summary['fish_tracked']} fish, richness {summary['richness']}", flush=True)


def main():
    os.chdir(REPO)                   # config.yaml paths are relative to the repo root
    # classify_every 10 (config: 3): D6a dominates the run time; each track is still classified
    # when it appears and its verdict averages several frames
    cfg = replace(InferenceConfig.from_yaml(), classify_every=10)
    print(f"Loading models... detector {cfg.detector_ckpt} (conf {cfg.conf_threshold}), "
          f"classifier {cfg.classifier_ckpt} (logit tau {cfg.logit_tau}), track start {cfg.track_thresh}, "
          f"code {git_version()}", flush=True)
    for f in (cfg.detector_ckpt, cfg.classifier_ckpt, cfg.classifier_prior):
        if f and not os.path.exists(f):
            sys.exit(f"missing {f}: copy it into models/ first")
    models = load_models(cfg)
    name = socket.gethostname()
    print(f"Worker {name} polling {URL}", flush=True)
    last_cleanup = 0.0
    while True:
        if time.time() - last_cleanup > 3600:
            last_cleanup = time.time()
            try:
                cleanup_guests()
            except Exception as e:   # never let housekeeping stop the queue
                print(f"  guest cleanup failed: {e}", flush=True)
        try:
            job = call("POST", "/rest/v1/rpc/claim_run", {"p_worker": name})
        except Exception as e:       # network blip / paused project: keep polling
            detail = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
            print(f"  poll failed: {e} {detail}", flush=True)
            time.sleep(30)
            continue
        if not job:
            time.sleep(POLL_SECONDS)
            continue
        try:
            handle(job, models, cfg)
        except Exception as e:
            traceback.print_exc()
            try:
                set_run(job["run_id"], status="failed", error=f"{type(e).__name__}: {e}"[:2000])
            except Exception:
                traceback.print_exc()


if __name__ == "__main__":
    main()
