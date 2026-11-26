from utils.config import CONFIG


def log_simple(*args, always_print=False):
    """
    Simple logging

    :param args: Text to print
    :param print_anyway [bool]: Ignore verbose flag
    """
    if always_print or CONFIG.verbose:
        print(*args)
