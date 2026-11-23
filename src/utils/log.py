from utils.config import CONFIG


def log_simple(*args, verbose=False):
    """
    Simple logging

    :param args: Text to print
    :param print_anyway [bool]: Ignore verbose flag
    """
    if verbose or CONFIG.verbose:
        print(*args)
