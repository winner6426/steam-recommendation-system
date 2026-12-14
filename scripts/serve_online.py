"""Run the online interleaving study: python scripts/serve_online.py [--config configs/online.yaml]
[--host 0.0.0.0] [--port 8100] [--study NAME]

Participants open the printed URL. Ratings go to <log_dir>/<study>/log.sqlite (see docs/online-test.md).
"""

import argparse

from steamrec.common import read_yaml
from steamrec.online.server import serve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/online.yaml")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--study", help="override the study name (a new log)")
    args = parser.parse_args(argv)
    config = read_yaml(args.config)
    for key in ("host", "port", "study"):
        if getattr(args, key):
            config[key] = getattr(args, key)
    serve(config)


if __name__ == "__main__":
    main()
