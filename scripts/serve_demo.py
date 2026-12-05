"""Run the local demo page: python scripts/serve_demo.py [--config configs/demo.yaml] [--port 8000]

Needs a bundle from scripts/export_bundle.py and the review database (paths in the config).
"""

import argparse

from steamrec.common import read_yaml
from steamrec.serving.demo import serve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--bundle", help="override the bundle path of the config")
    parser.add_argument("--port", type=int, help="override the port of the config")
    args = parser.parse_args(argv)
    config = read_yaml(args.config)
    if args.bundle:
        config["bundle"] = args.bundle
    if args.port:
        config["port"] = args.port
    serve(config)


if __name__ == "__main__":
    main()
