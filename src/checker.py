from typing import TypeGuard


def check_valid_output(output) -> TypeGuard[list[str]]:
    """
    Check if the output is a list of top 5 string names
    """

    return (
        isinstance(output, list)
        and len(output) == 5
        and all(isinstance(x, str) for x in output)
    )


