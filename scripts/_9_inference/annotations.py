"""
Every fish's full track as annotations a researcher can load elsewhere, in one zip:

    tracks.csv       one row per box: track_id, frame, time_s, x, y, w, h (pixels, top-left), label,
                     level, confidence (the verdict is per fish, so it repeats along the track)
    tracks.json      the same, grouped per fish
    annotations.xml  CVAT for video 1.1: one track per fish, labelled with its verdict
    cvat_labels.json the labels, for CVAT's raw label editor when creating the task

CVAT: create a task from the same video, paste cvat_labels.json into Labels -> Raw, then
Actions -> Upload annotations -> "CVAT 1.1" -> this zip (or annotations.xml).
Frames count from 0, as in CVAT.
"""

import csv
import io
import json
import zipfile
from xml.sax.saxutils import quoteattr


def label_of(v):
    """CVAT label for a verdict: the species, genus or family name; 'fish' if never classified."""
    return "fish" if v is None or v["level"] == "unidentified" else v["name"]


def fish_records(tracks, verdicts):
    by_id = {v["track_id"]: v for v in verdicts}
    out = []
    for t in tracks:
        v = by_id.get(t["track_id"])
        boxes = [[int(f), *(round(float(c), 1) for c in b)] for f, b in t["frames"]]
        out.append({"track_id": int(t["track_id"]), "label": label_of(v),
                    "level": v["level"] if v else "unidentified",
                    "confidence": None if v is None or v["confidence"] is None else round(float(v["confidence"]), 4),
                    "first_frame": boxes[0][0] if boxes else None,
                    "last_frame": boxes[-1][0] if boxes else None,
                    "boxes": boxes})               # [frame, x, y, w, h]
    return out


def to_csv(fish, fps):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["track_id", "frame", "time_s", "x", "y", "w", "h", "label", "level", "confidence"])
    for f in fish:
        for fr, x, y, bw, bh in f["boxes"]:
            w.writerow([f["track_id"], fr, round(fr / fps, 3) if fps else "", x, y, bw, bh,
                        f["label"], f["level"], "" if f["confidence"] is None else f["confidence"]])
    return buf.getvalue()


def to_cvat_xml(fish, name, n_frames, width, height):
    """CVAT for video 1.1. Every box is a keyframe; CVAT interpolates the few frames a track
    was missed in, and an outside box after the last frame ends the track there."""
    labels = sorted({f["label"] for f in fish})
    out = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>",
           "  <meta>", "    <task>", f"      <name>{quote(name)}</name>", f"      <size>{n_frames}</size>",
           "      <mode>interpolation</mode>", "      <overlap>0</overlap>",
           "      <start_frame>0</start_frame>", f"      <stop_frame>{max(n_frames - 1, 0)}</stop_frame>",
           "      <labels>", *(f"        <label><name>{quote(l)}</name><type>rectangle</type><attributes/></label>"
                               for l in labels), "      </labels>",
           f"      <original_size><width>{width}</width><height>{height}</height></original_size>",
           "    </task>", "  </meta>"]
    for i, f in enumerate(fish):
        if not f["boxes"]:
            continue
        out.append(f'  <track id="{i}" label={quoteattr(f["label"])} source="auto">')
        box = '    <box frame="{}" outside="{}" occluded="0" keyframe="1" xtl="{:.2f}" ytl="{:.2f}" xbr="{:.2f}" ybr="{:.2f}" z_order="0"/>'
        for fr, x, y, bw, bh in f["boxes"]:
            out.append(box.format(fr, 0, x, y, x + bw, y + bh))
        fr, x, y, bw, bh = f["boxes"][-1]
        if fr + 1 < n_frames:
            out.append(box.format(fr + 1, 1, x, y, x + bw, y + bh))
        out.append("  </track>")
    out.append("</annotations>")
    return "\n".join(out) + "\n"


def quote(s):
    return quoteattr(s)[1:-1]


def write_zip(path, tracks, verdicts, video_name, fps, n_frames, width, height):
    fish = fish_records(tracks, verdicts)
    meta = {"video": video_name, "fps": fps, "frames": n_frames, "width": width, "height": height,
            "box_format": "[frame, x, y, w, h], pixels, top-left corner, frames from 0"}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("tracks.csv", to_csv(fish, fps))
        z.writestr("tracks.json", json.dumps({**meta, "fish": fish}))
        z.writestr("annotations.xml", to_cvat_xml(fish, video_name, n_frames, width, height))
        z.writestr("cvat_labels.json", json.dumps(
            [{"name": l, "type": "rectangle", "attributes": []} for l in sorted({f["label"] for f in fish})], indent=2))
    return path


if __name__ == "__main__":
    import tempfile
    import xml.etree.ElementTree as ET
    tracks = [{"track_id": 3, "frames": [(5, [10, 20, 30, 40]), (6, [12, 20, 30, 40])]},
              {"track_id": 4, "frames": [(9, [0, 0, 5, 5])]}]
    verdicts = [{"track_id": 3, "level": "genus", "name": "Lutjanus", "confidence": 0.7, "n_frames": 2},
                {"track_id": 4, "level": "unidentified", "name": "unidentified", "confidence": None, "n_frames": 1}]
    p = write_zip(tempfile.mktemp(suffix=".zip"), tracks, verdicts, "a&b.mp4", 25.0, 10, 640, 480)
    z = zipfile.ZipFile(p)
    rows = list(csv.DictReader(io.StringIO(z.read("tracks.csv").decode())))
    assert len(rows) == 3 and rows[1]["frame"] == "6" and rows[1]["label"] == "Lutjanus" and rows[2]["label"] == "fish"
    root = ET.fromstring(z.read("annotations.xml"))
    t3, t4 = root.findall("track")
    assert [b.get("outside") for b in t3] == ["0", "0", "1"] and t3[2].get("frame") == "7"
    assert len(t4) == 1 and t4[0].get("xbr") == "5.00"        # last frame of the video: no outside box
    assert json.loads(z.read("tracks.json"))["fish"][0]["boxes"][0] == [5, 10.0, 20.0, 30.0, 40.0]
    print("annotations self-check OK")
