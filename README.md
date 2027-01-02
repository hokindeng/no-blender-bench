<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://no-blender-bench.com/nbb-icon-white.svg">
    <img src="https://no-blender-bench.com/nbb-icon.svg" width="128" alt="No Blender Bench logo">
  </picture>
</p>
<h1 align="center"><b><i>No Blender Bench</i></b></h1>
<p align="center">
  <strong>Does Code-Driven Video Generation Need Blender?</strong><br>
  <a href="https://hokindeng.com/no-blender-bench.pdf">Paper</a> ·
  <a href="https://no-blender-bench.com/">Website</a> ·
  <a href="https://huggingface.co/datasets/Omni-Reason/no-blender-bench">Dataset</a>
</p>

Your agent gets one sentence, and one attempt to write a program that makes a five-second video of it.

## Quick start

You need Linux on x86-64, Docker and Python 3.11 or newer.

```sh
git clone --depth 1 https://github.com/hokindeng/no-blender-bench && cd no-blender-bench

# test your machine with a recorded program, without a model
python3 bench.py check

# one prompt
python3 bench.py codex               # your Codex login
python3 bench.py claude-code         # your Claude Code login
python3 bench.py my_agent.py         # your own agent, see below

# five prompts, or all 1,000 (one model call each)
python3 bench.py codex --sample
python3 bench.py codex --all
```

**Your own agent** is a file with one function:

```python
def agent(prompt):
    return my_model(prompt)  # the text of one Python program
```

The programs, the videos and a table are in `runs/`. Repeat a command to go on with an interrupted run.
