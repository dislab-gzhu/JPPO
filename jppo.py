import argparse
import importlib
import sys


# Dispatches the public CLI to a model backend.
BACKENDS = {
    "qwen": "main_qwen",
    "blip2": "main_blip2",
}


# Parses the common --model selector and forwards all remaining arguments.
def parse_dispatch(argv: list[str]) -> tuple[str, list[str]]:
    parser = argparse.ArgumentParser(
        "JPPO",
        add_help=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", "--backend", dest="model")
    parser.add_argument("-h", "--help", action="store_true")
    args, remaining = parser.parse_known_args(argv)

    if args.help and not args.model:
        models = ", ".join(BACKENDS)
        print(f"usage: python jppo.py --model {{{models}}} [backend arguments]")
        print("")
        print(
            "Select a backend with --model. Use --help with a model to show backend options."
        )
        raise SystemExit(0)

    if not args.model:
        parser.error("--model is required")

    model = args.model.lower().replace("-", "")
    if model not in BACKENDS:
        parser.error(
            f"Unsupported model '{args.model}'. Supported models: {', '.join(BACKENDS)}"
        )

    if args.help:
        remaining.append("--help")

    return model, remaining


# Imports the selected backend and runs its native parser and main function.
def main() -> None:
    model, remaining = parse_dispatch(sys.argv[1:])
    module_name = BACKENDS[model]
    module = importlib.import_module(module_name)
    sys.argv = [f"{module_name}.py", *remaining]
    module.main(module.parse_args())


if __name__ == "__main__":
    main()
