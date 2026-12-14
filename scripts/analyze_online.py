"""Analyse an online interleaving study log: python scripts/analyze_online.py
[--config configs/online.yaml] [--study NAME] [--log PATH] [--out PATH]

Prints a short summary and writes the full analysis JSON next to the log (default
<log_dir>/<study>/analysis.json). The primary test is fixed in steamrec/online/analysis.py.
"""

import argparse
import json
from pathlib import Path

from steamrec.common import read_yaml
from steamrec.online.analysis import analyse, summary
from steamrec.online.store import StudyLog


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/online.yaml")
    parser.add_argument("--study")
    parser.add_argument("--log", help="path of log.sqlite (overrides config/study)")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    config = read_yaml(args.config)
    study = args.study or config["study"]
    path = Path(args.log) if args.log else Path(config["log_dir"]) / study / "log.sqlite"
    if not path.is_file():
        parser.error(f"no study log at {path}")
    log = StudyLog(path)
    meta = log.meta()
    result = analyse(log.rows(), meta["arms"], log.overlaps(), meta["k"])
    result["study"] = meta.get("study", study)
    result["design"] = meta
    log.close()
    out = Path(args.out) if args.out else path.with_name("analysis.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary(result))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
