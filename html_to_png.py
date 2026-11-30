#!/usr/bin/env python3

# DISCLAIMER:
# This is considered external and not related to the program flow itself, this is for convenience use only
# Check if your dependencies exist before running this

# Jupyter needs manual trust on every reload, might as well just convert them to png
# NOTE: The wkhtmltoimage cli command is REQUIRED

import os
from contextlib import redirect_stdout
from pathlib import Path

import imgkit
from alive_progress import alive_bar

plot_dir = Path("out/plot/")


def translate_html(p: Path):
    if p.suffix != ".html":
        raise NotImplementedError

    i = str(p.resolve())
    o = str(p.parent.resolve() / f"{p.stem}.png")

    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        imgkit.from_file(i, o, options={"log-level": "none"})


def main():
    files = list(plot_dir.rglob("*.html"))
    with alive_bar(len(files), title="Converting htmls to png") as bar:
        for f in files:
            translate_html(f)
            bar()
    print(f"All htmls in {plot_dir} are converted to png files.")


if __name__ == "__main__":
    main()
