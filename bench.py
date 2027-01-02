#!/usr/bin/env python3
"""No Blender Bench. You need Linux on x86-64, Docker and Python 3.11 or newer. No Python packages.

    python3 bench.py check                     run a recorded program, no model: is this machine ready?
    python3 bench.py codex [MODEL]             Codex, with your login
    python3 bench.py claude-code [MODEL]       Claude Code, with your login
    python3 bench.py my_agent.py               your own agent: a file with a function agent(prompt)

        --route pure                           Pure Code: only Python and NumPy. This is the default
        --route astra                          Astra's "Blender": our own small renderer
        --route blender                        Original Blender
        --route all                            all three, one after the other

        --sample                               five prompts, one of each category, in place of one
        --all                                  all 1,000 prompts
        --task F043 F005                       these prompts
        --limit 7200                           seconds a program may run. The default is 900, as in the paper, where
                                               Blender had 64 CPU threads. With 8 it can need 7200

YOUR OWN AGENT is a file with one function. It gets the whole prompt and returns the text of one Python program:

    def agent(prompt):
        return my_model(prompt)

It has one attempt per prompt and does not see what the program does, as in the paper. A program that fails counts.
Programs run in a container without network, with 12 GiB of memory.

RESULTS are in runs/NAME, for example runs/codex: the programs, the videos and attempts.csv. Repeat a command to go on
with an interrupted run or to print the table again. To start from zero, for example with a changed agent, rename the
folder.

A video is playable if it has 120 frames of 1024 x 1024 at 24 fps. Playable does not mean good: look at the videos.
"""
import argparse
import csv
import importlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
NAMES = {"pure": "Pure Code", "astra": "Astra's \"Blender\"", "blender": "Original Blender"}
SAMPLE = ["F001", "F002", "F003", "F004", "F005"]
FIELDS = ["task", "route", "playable", "write_s", "run_s", "error"]


def rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


PROMPTS = {r["task"]: r for r in rows(ROOT / "prompts.csv")}


# The sandbox

def image(route):
    if not shutil.which("docker"):
        sys.exit("Docker is not installed.")
    print(f"Preparing the container for {NAMES[route]}. The first time takes a few minutes.", flush=True)
    if subprocess.run(["docker", "build", "--platform=linux/amd64", "-q", "-t", f"no-blender-bench:{route}",
                       "--target", route, "-f", str(ROOT / "workflows" / "Dockerfile"), str(ROOT)],
                      stdout=subprocess.DEVNULL).returncode:
        sys.exit("The container was not built. Docker says why above.")


def render(route, program, movie, limit, frames=120):
    """Run one program offline. Returns (seconds, error). The movie exists only if all frames are there."""
    name = "nbb-" + uuid.uuid4().hex
    docker = ["docker", "run", "--rm", "-i", "--name", name, "--platform=linux/amd64", "--network=none", "--read-only",
              "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=2048", "--memory=12g",
              "--memory-swap=12g", "--user=65534:65534", "--tmpfs=/tmp:size=4g,mode=1777",
              "-e", f"NBB_FRAMES={frames}",  # only the Blender host reads it, for a short check
              f"no-blender-bench:{route}"]
    with tempfile.TemporaryFile() as video:
        start = time.monotonic()
        try:
            done = subprocess.run(docker, input=program, stdout=video, stderr=subprocess.PIPE, timeout=limit)
            seconds = round(time.monotonic() - start, 3)
        except subprocess.TimeoutExpired:
            return limit, f"over {limit} seconds"
        finally:  # also after Ctrl-C: the container would go on by itself
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        message = done.stderr.decode(errors="replace").strip()
        if done.returncode == 125:
            sys.exit("Docker could not start the container.\n" + message[-2000:])
        if done.returncode == 137:
            return seconds, "out of memory"
        if done.returncode:
            return seconds, message.splitlines()[-1][:300] if message else f"exit code {done.returncode}"
        # Count the frames in a fresh container, because the program could have changed its own.
        video.seek(0)
        probe = subprocess.run(["docker", "run", "--rm", "-i", "--network=none", f"no-blender-bench:{route}",
                                "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                                "stream=width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", "-"],
                               stdin=video, capture_output=True, text=True).stdout.strip()
        if probe != f"1024,1024,24/1,{frames}":
            return seconds, f"not {frames} frames of 1024 x 1024 at 24 fps: {probe}"
        video.seek(0)
        with open(movie, "wb") as f:
            shutil.copyfileobj(video, f)
    return seconds, ""


# The agents

def codex(prompt, model):
    with tempfile.TemporaryDirectory() as folder:  # the command of the study
        command = ["codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check", "-s", "read-only",
                   "-m", model or "gpt-6.3-astra", "-c", 'model_reasoning_effort="medium"', "-o", "answer", "-"]
        done = subprocess.run(command, input=prompt, cwd=folder, capture_output=True, text=True, timeout=900)
        if done.returncode:
            raise RuntimeError(done.stderr.strip()[-500:])
        return (Path(folder) / "answer").read_text(encoding="utf-8")


def claude_code(prompt, model):
    with tempfile.TemporaryDirectory() as folder:
        command = ["claude", "-p", "--safe-mode", "--tools", "", "--no-session-persistence"]
        if model:
            command += ["--model", model]
        done = subprocess.run(command, input=prompt, cwd=folder, capture_output=True, text=True, timeout=900)
        if done.returncode:
            raise RuntimeError((done.stderr or done.stdout).strip()[-500:])
        return done.stdout


def load_agent(name, model):
    for known, program, ask in (("codex", "codex", codex), ("claude-code", "claude", claude_code)):
        if name == known:
            if not shutil.which(program):
                sys.exit(f"The program `{program}` is not installed.")
            return lambda prompt: ask(prompt, model)
    path = Path(name).resolve()
    if path.suffix != ".py" or not path.is_file():
        sys.exit(f"{name} is not codex, claude-code or a Python file.")
    sys.path.insert(0, str(path.parent))
    module = importlib.import_module(path.stem)
    return getattr(module, "agent", None) or sys.exit(f"{name} needs a function agent(prompt).")


# The commands

def check(routes, limit):
    for route in routes:
        image(route)
    with tempfile.TemporaryDirectory() as folder:
        for route in routes:
            frames = 2 if route == "blender" else 120  # a whole Blender video is slow on a small machine
            program = (ROOT / "workflows" / route / "example.py").read_bytes()
            seconds, error = render(route, program, Path(folder) / "movie.mp4", limit, frames)
            if error:
                sys.exit(f"{NAMES[route]} gave no playable video: {error}")
            print(f"{NAMES[route]} works: {frames} frames in {seconds:.1f} s", flush=True)


def save(attempts, table):
    new = table.with_suffix(".new")
    with open(new, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(attempts.values())
    new.replace(table)


def run(name, model, tasks, routes, limit):
    if not set(tasks) <= PROMPTS.keys():
        sys.exit("Unknown task. The prompts are F001 to F1000, listed in prompts.csv.")
    agent = load_agent(name, model)
    label = Path(name).stem + (f"-{model}" if model else "")
    folder = Path("runs") / re.sub(r"[^\w.-]+", "-", label)
    folder.mkdir(parents=True, exist_ok=True)
    table = folder / "attempts.csv"
    attempts = {(r["task"], r["route"]): r for r in rows(table)} if table.exists() else {}
    if attempts:
        print(f"Going on with the run in {folder}. To start from zero, rename this folder.", flush=True)
    for route in routes:
        image(route)
    for task in tasks:
        for route in routes:
            program = folder / f"{task}-{route}.py"
            attempt = attempts.get((task, route))
            if not attempt:  # one attempt: an answer that is there is never asked for again
                instruction = (ROOT / "workflows" / route / "instruction.txt").read_text(encoding="utf-8")
                start = time.monotonic()
                try:
                    answer = agent(instruction + PROMPTS[task]["prompt"])
                    if not isinstance(answer, str):
                        raise TypeError("agent(prompt) must return text")
                except Exception as error:
                    sys.exit(f"{task} {route}: the agent gave no answer. {type(error).__name__}: {error}\n"
                             "Nothing was recorded for it. Repeat the command to go on.")
                write_s = round(time.monotonic() - start, 3)
                answer = re.sub(r"^\s*```\w*\s*|\s*```\s*$", "", answer).strip() + "\n"
                program.write_text(answer, encoding="utf-8")
                attempt = attempts[task, route] = {"task": task, "route": route, "playable": "", "write_s": write_s}
                save(attempts, table)
            if attempt["playable"] == "":  # the program did not run yet
                run_s, error = render(route, program.read_bytes(), program.with_suffix(".mp4"), limit)
                attempt.update(playable="0" if error else "1", run_s=run_s, error=error)
                save(attempts, table)
                print(f"{task}  {NAMES[route]:<17}  {'failed: ' + error if error else 'playable'}  "
                      f"{float(attempt['write_s']):.1f} s writing, {run_s:.1f} s running", flush=True)
    report(attempts)
    print(f"Running time depends on the machine. The paper used 64 CPU threads.\nEverything is in {folder}.")


def report(attempts):
    attempts = {key: a for key, a in attempts.items() if a["playable"]}
    routes = [r for r in NAMES if any(route == r for task, route in attempts)]
    print(f"\n{'':<18}{'Playable':>10}{'Writing':>10}{'Running':>10}{'Total':>10}"
          "   Paper, same prompts: playable, total")
    for route in routes:
        tasks = [t for t, r in attempts if r == route]
        count = sum(attempts[t, route]["playable"] == "1" for t in tasks)
        # Times are means over the prompts where every workflow of this run gave a playable video, as in the paper.
        timed = [attempts[t, route] for t in tasks
                 if all((t, r) in attempts and attempts[t, r]["playable"] == "1" for r in routes)]
        times = f"{'-':>10}" * 3
        if timed:
            write_s, run_s = mean(float(a["write_s"]) for a in timed), mean(float(a["run_s"]) for a in timed)
            times = f"{write_s:>8.1f} s{run_s:>8.1f} s{write_s + run_s:>8.1f} s"
        paper = [PROMPTS[t] for t in tasks if PROMPTS[t][route + "_s"]]
        paper_timed = [float(p[route + "_s"]) for p in paper if all(p[r + "_s"] for r in routes)]
        paper_s = f"{mean(paper_timed):.1f} s" if paper_timed else "-"
        print(f"{NAMES[route]:<18}{count:>6}/{len(tasks):<4}{times}   {len(paper)}/{len(tasks)}, {paper_s}")


def main():
    for stop in (signal.SIGINT, signal.SIGTERM):  # Ctrl-C and `kill` also stop the container
        signal.signal(stop, lambda *_: sys.exit("Stopped. Repeat the command to go on."))
    p = argparse.ArgumentParser()
    p.format_help = lambda: __doc__  # for --help
    p.add_argument("agent")
    p.add_argument("model", nargs="?")
    p.add_argument("--route", choices=[*NAMES, "all"], default="pure")
    some = p.add_mutually_exclusive_group()
    some.add_argument("--sample", action="store_true")
    some.add_argument("--all", action="store_true")
    some.add_argument("--task", nargs="+")
    p.add_argument("--limit", type=int, default=900)
    a = p.parse_args()
    routes = list(NAMES) if a.route == "all" else [a.route]
    tasks = a.task or (list(PROMPTS) if a.all else SAMPLE if a.sample else ["F043"])
    if a.agent == "check":
        check(routes, a.limit)
    else:
        run(a.agent, a.model, tasks, routes, a.limit)


if __name__ == "__main__":
    main()
