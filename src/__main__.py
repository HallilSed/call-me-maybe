import argparse
from src.runner import run


def main() -> None:

    """
    The main() is the entry point for the program
    where we parse the arguments as an inputs dynamically
    """

    parse = argparse.ArgumentParser(
        description="call-me-maybe Function caller")
    parse.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json")

    parse.add_argument("--input",
                       default="data/input/function_calling_tests.json")

    parse.add_argument("--output",
                       default="data/ouput/function_calling_result.json")

    args = parse.parse_args()

    run(args.functions_definition, args.input, args.output)


if __name__ == "__main__":
    main()
