"""r013 A1: context for an isolated first target only."""


def plan(x):
    """Expand the ordered CA partition into one half-open window per target."""
    windows = [group for group in x["groups"] for _ in range(*group)]
    if len(windows) >= 2 and windows[0] == (0, 1):
        first, right = x["lengths"][:2]
        # Two wrapper tokens and one marker per chunk.
        if 2 + first + right + 2 <= x["cap"]:
            windows[0] = (0, 2)
    return windows
