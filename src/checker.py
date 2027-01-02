from typing import TypeGuard, Literal, TypedDict


class Run(TypedDict):
    label: str
    output: list[str] | None
    error: bool


class ValidRun(TypedDict):
    label: str
    output: list[str]
    error: Literal[False]


def check_valid_run(run: Run) -> TypeGuard[ValidRun]:
    """
    Check if a run is valid or in other words:
    1. the output key is not None
    2. error is false
    """
    return (run["output"] is not None and not run["error"])

    
def check_valid_output(output) -> TypeGuard[list[str]]:
    """
    Check if the output is a list of top 5 string names
    """

    return (
        isinstance(output, list)
        and len(output) == 5
        and all(isinstance(x, str) for x in output)
    )

