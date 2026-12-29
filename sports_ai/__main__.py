"""Command line: python -m sports_ai {download,develop,holdout,report,trial,evaluate,run}"""
import argparse


def main():
    parser = argparse.ArgumentParser(prog="sports_ai", description=__doc__)
    parser.add_argument("command", choices=("download", "develop", "holdout", "report", "trial", "evaluate", "run"))
    parser.add_argument("--offline", action="store_true", help="run: use cached files only")
    args = parser.parse_args()
    if args.command == "download":
        from . import download
        download.everything()
    elif args.command == "run":
        from . import engine
        engine.run(refresh=not args.offline)
    elif args.command in ("trial", "evaluate"):
        from . import learning
        getattr(learning, args.command)()
    else:
        from . import research
        getattr(research, args.command)()


if __name__ == "__main__":
    main()
