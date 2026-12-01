r"""Step 3.1: the tracker's ground truth. Turn the labellers' CVAT exports (whatever shape they
arrived in) into one table, labels/tracks.csv: 953 fish followed box by box through 760 OzFish
clips of 20 species. The labelled fish are the expert's fish at frame 60 plus any others the
labeller followed; the rest of each scene is unlabelled.

Handles the three shapes seen so far, nested in any way:
  * per-clip task export    <rank>__<clip>[_done].xml   (CVAT for video 1.1, <task> meta)
  * per-clip export zipped  <rank>__<clip>_done.zip -> annotations.xml
  * whole-project export    annotations.xml with <project> meta, many <task>s, project-global
                            frame numbers (each task offset by the sizes of the tasks before it)

Every clip is checked against <clips>/clip_paths.csv: it must exist and belong to the
species of the zip it came from. Frame numbers are checked by the preloaded `reference` box,
which sits on local frame 60 (unless the labeller moved it).

    python _31_collect_labels.py labels/annotations_raw
"""
import argparse
import collections
import csv
import hashlib
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLIP_PATHS = HERE.parents[2] / "data" / "results" / "stage3_clips" / "clip_paths.csv"   # the labelled clips
CLIP_RE = re.compile(r"(\d{3})__([A-Z]\d{6}_[LR]\.(?:avi|MP4)\.\d+)")


def xml_docs(name, data):
    """Yield (name, xml_bytes) from a zip/xml blob, recursing into nested zips.
    A per-clip zip holds a bare annotations.xml, so it is named after the zip."""
    if name.lower().endswith(".xml"):
        yield name, data
        return
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            if not n.endswith("/"):
                yield from xml_docs(name if n == "annotations.xml" else n, z.read(n))                     if n.lower().endswith(".zip") else                     xml_docs(n if n != "annotations.xml" else name[:-4] + ".xml", z.read(n))


def parse_doc(name, data):
    """Return {clip_id: (rank, [(track_key, label, frame, x0, y0, x1, y1, outside, source)])}."""
    root = ET.fromstring(data)
    meta = root.find("meta")
    tasks = {}                                   # task_id -> (rank, clip, offset)
    if meta.find("project") is not None:
        off = 0
        for t in meta.find("project/tasks"):
            m = CLIP_RE.search(t.findtext("name"))
            tasks[t.findtext("id")] = (m.group(1), m.group(2), off)
            off += int(t.findtext("size"))
    else:
        t = meta.find("task")
        m = CLIP_RE.search(t.findtext("name")) or CLIP_RE.search(name)
        tasks[None] = (m.group(1), m.group(2), 0)
    out = collections.defaultdict(list)
    for tr in root.iter("track"):
        rank, clip, off = tasks[tr.get("task_id")]
        for b in tr.iter("box"):
            src = b.find("attribute[@name='source']")
            out[(rank, clip)].append((tr.get("id"), tr.get("label"), int(b.get("frame")) - off,
                                      float(b.get("xtl")), float(b.get("ytl")),
                                      float(b.get("xbr")), float(b.get("ybr")),
                                      int(b.get("outside")), src.text if src is not None else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", help="folder of the labellers' zips, one per species")
    ap.add_argument("--out", default=str(HERE / "labels" / "tracks.csv"))
    a = ap.parse_args()

    clips = {}
    for r in csv.DictReader(open(CLIP_PATHS, newline="")):
        clips[r["clip"][:-4]] = r                 # strip .mp4
    seen_hash, rows, report = {}, [], []
    for z in sorted(Path(a.raw).glob("*.zip")):
        h = hashlib.md5(z.read_bytes()).hexdigest()
        if h in seen_hash:
            report.append(f"SKIP {z.name}: identical to {seen_hash[h]} (wrong file uploaded)")
            continue
        seen_hash[h] = z.name
        n_clip, bad_sp, bad_ref, n_fish = 0, [], 0, 0
        clip_tracks = collections.defaultdict(list)
        for name, data in xml_docs(z.name, z.read_bytes()):
            for key, boxes in parse_doc(name, data).items():
                clip_tracks[key].extend(boxes)
        known = {k: clips[k[1]] for k in clip_tracks if k[1] in clips}
        missing = [f"{r}__{c}" for r, c in clip_tracks if c not in clips]
        species = collections.Counter(v["species"] for v in known.values()).most_common(1)[0][0]
        for (rank, clip), boxes in sorted(clip_tracks.items()):
            info = known.get((rank, clip))
            if info is None or info["species"] != species:
                bad_sp.append(f"{rank}__{clip} -> {info and info['species']}")
                continue
            ref = [b for b in boxes if b[1] == "reference" and not b[7]]
            if ref and min(abs(b[2] - 60) for b in ref) != 0:
                bad_ref += 1
            fish = [b for b in boxes if b[1] == "fish"]
            if not fish:
                continue
            n_clip += 1
            n_fish += len({b[0] for b in fish})
            for b in fish:
                rows.append({"path": info["path"], "species": info["species"], "rank": rank,
                             "fold": info["fold"], "test_eligible": info["test_eligible"],
                             "station": info["station"], "track": b[0], "frame": b[2],
                             "x0": b[3], "y0": b[4], "x1": b[5], "y1": b[6],
                             "outside": b[7], "source": b[8]})
        report.append(f"{z.name} [{species}]: {n_clip} clips, {n_fish} fish tracks"
                      + (f", {len(bad_sp)} clips not in clip_paths or other species: {bad_sp[:3]}" if bad_sp else "")
                      + (f", {bad_ref} clips reference box off frame 60" if bad_ref else ""))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(report))
    print(f"\nwrote {len(rows)} boxes to {a.out}")


if __name__ == "__main__":
    main()
