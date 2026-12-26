"""What a call does, in a form that can be compared between two processes."""


def outcome(function, *args, **kwargs):
    """`("value", result)`, or `("raises", name of the class, message)`."""
    try:
        return ("value", function(*args, **kwargs))
    except Exception as e:
        return ("raises", type(e).__name__, str(e))
