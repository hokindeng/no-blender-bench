"""The Gemini judge of the paper: which of two videos of the same prompt is better?

    pip install opencv-python-headless==4.11.0.86
    gcloud auth application-default login
    export GOOGLE_CLOUD_PROJECT=...        # a project with Vertex AI

    python3 judge/judge.py runs/codex/pure runs/codex/blender

This compares runs/codex/F001-pure.mp4 with runs/codex/F001-blender.mp4, and so on for every prompt that has both.
The two can come from different agents, or from the paper: download videos/generation from the dataset and use
videos/generation/pure, videos/generation/v16 (Astra's "Blender") and videos/generation/blender.

Each pair is two paid requests to Gemini: every video is shown once as A and once as B. Gemini sees a sheet of
20 frames of each video, with the text in template.txt. It does not see the videos, names, times or costs.

The answers are in runs/judge-FIRST-SECOND.csv. Repeat a command to go on or to print the scores again.
A score is the share of the first videos that Gemini prefers: 50% is even, and a tie counts as half. A pair that
Gemini could not assess is left out. The score is the opinion of a model. No people rated the videos.

The requests go to Gemini 3.5 Flash on Vertex AI, as in the paper. Google keeps it there until at least May 2027.
The Gemini API with an API key does not work here: it answers with Gemini 3.6 Flash in its place.

The second judge of the paper, GPT-6.3 Astra, got the same text and sheets through Codex. For video editing
the sheet of the source came first, and {order} in the text was "reference source (do not rate), A, B".

The sheets of the paper are in judge-sheets in the dataset. Sheets made on another machine can differ from them by about
one level of 255.
"""
import base64
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = "gemini-3.5-flash"
URL = "https://aiplatform.googleapis.com/v1/projects/{}/locations/global/publishers/google/models/" + MODEL
QUESTIONS = ["use", "realism", "adherence"]
FIELDS = ["task", "first_is", *QUESTIONS, "model"]


def sheet(movie):
    """20 frames of a video, 4 per second, in rows of four, as a JPEG."""
    video = cv2.VideoCapture(str(movie))
    tile = 288
    canvas = np.full((5*tile, 4*tile, 3), 114, np.uint8)
    for i in range(120):
        ok, frame = video.read()
        if not ok:
            sys.exit(f"{movie} does not have 120 frames.")
        if i % 6 == 3:
            scale = tile / max(frame.shape[:2])
            h, w = (round(n*scale) for n in frame.shape[:2])
            y, x = divmod(i // 6, 4)
            y, x = y*tile + (tile - h)//2, x*tile + (tile - w)//2
            canvas[y:y + h, x:x + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def request(prompt, sheets):
    template = (HERE / "template.txt").read_text(encoding="utf-8")
    text = template.replace("{order}", "A, B").replace("{task}", json.dumps(prompt, ensure_ascii=False))
    images = [{"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(s).decode()}} for s in sheets]
    letter = {"type": "STRING", "enum": ["A", "B", "T", "U"]}  # T is a tie, U is "cannot assess"
    return {"contents": [{"role": "user", "parts": [*images, {"text": text}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 4096, "responseMimeType": "application/json",
                                 "responseSchema": {"type": "OBJECT", "required": QUESTIONS,
                                                    "properties": {q: letter for q in QUESTIONS}}}}


@lru_cache(1)
def token(half_hour):
    """A token works for one hour. A new half_hour gets a new one."""
    command = [shutil.which("gcloud") or "gcloud", "auth", "application-default", "print-access-token"]
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def ask(body, project):
    """Returns the three letters. Tries three times."""
    for attempt in range(3):
        try:
            headers = {"Content-Type": "application/json", "x-goog-user-project": project,
                       "Authorization": "Bearer " + token(time.time() // 1800)}
            post = urllib.request.Request(URL.format(project) + ":generateContent", json.dumps(body).encode(), headers)
            with urllib.request.urlopen(post, timeout=120) as f:
                reply = json.load(f)
            if reply["modelVersion"] != MODEL:
                error = f"{reply['modelVersion']} answered in place of {MODEL}."
                break
            parts = reply["candidates"][0]["content"]["parts"]
            answer = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
            if set(answer) != set(QUESTIONS) or not set(answer.values()) <= set("ABTU"):
                raise ValueError("not an answer to the three questions")
            return answer
        except urllib.error.HTTPError as e:
            error = f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}"
            if e.code in (400, 401, 403, 404):
                break
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            error = f"gcloud gave no token: {e}"
            break
        except (OSError, ValueError, LookupError) as e:
            error = f"{type(e).__name__}: {e}"
        time.sleep(2**attempt)
    raise RuntimeError(error)


def scores(rows):
    """For each question: the number of pairs and the mean score of the first video."""
    result = {}
    for q in QUESTIONS:
        pairs = {}
        for r in rows:
            value = None if r[q] == "U" else .5 if r[q] == "T" else float(r[q] == r["first_is"])
            pairs.setdefault(r["task"], {})[r["first_is"]] = value
        both = [(p["A"] + p["B"])/2 for p in pairs.values() if len(p) == 2 and None not in p.values()]
        result[q] = len(both), sum(both)/len(both) if both else None
    return result


def main():
    if len(sys.argv) != 3 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    first, second = ({p.name.split("-")[0]: p for p in sorted(Path(a).parent.glob(f"F*-{Path(a).name}.mp4"))}
                     for a in sys.argv[1:])
    tasks = [t for t in first if t in second]
    if not tasks:
        sys.exit("No prompt has a video in both. An argument is a folder and a workflow, such as runs/codex/pure.")
    with open(HERE.parent / "prompts.csv", encoding="utf-8", newline="") as f:
        prompts = {r["task"]: r["prompt"] for r in csv.DictReader(f)}
    name = "-".join(re.sub(r"[^\w.]+", "-", a).strip("-") for a in sys.argv[1:])
    table = Path("runs") / f"judge-{name}.csv"
    table.parent.mkdir(exist_ok=True)
    if not table.exists():
        table.write_text(",".join(FIELDS) + "\n")
    with open(table, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["task"] in tasks]
    done = {(r["task"], r["first_is"]) for r in rows}
    jobs = [(t, side) for t in tasks for side in "AB" if (t, side) not in done]
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if jobs and not project:
        sys.exit(f"{len(jobs)} requests to send. Set GOOGLE_CLOUD_PROJECT first.")
    print(f"{len(tasks)} pairs, {len(jobs)} requests to {MODEL}", flush=True)

    def judge(job):
        task, side = job
        sheets = [sheet(first[task]), sheet(second[task])]
        answer = ask(request(prompts[task], sheets if side == "A" else sheets[::-1]), project)
        return {"task": task, "first_is": side, **answer, "model": MODEL}

    with open(table, "a", newline="") as f, ThreadPoolExecutor(4) as pool:
        out = csv.DictWriter(f, FIELDS, lineterminator="\n")
        try:
            for row in pool.map(judge, jobs):
                out.writerow(row)
                f.flush()
                rows.append(row)
        except RuntimeError as e:
            sys.exit(f"Gemini gave no answer. {e}\nRepeat the command to go on.")
    print(f"\nGemini prefers {sys.argv[1]} to {sys.argv[2]}:")
    for q, (n, score) in scores(rows).items():
        print(f"  {q:<10}" + (f"{score:>6.1%}   of {n} pairs" if n else "     -   no pair with both answers"))
    print(f"Everything is in {table}.")


if __name__ == "__main__":
    main()
