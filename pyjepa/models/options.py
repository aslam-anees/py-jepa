"""Validate options before allocating model parameters."""

from difflib import get_close_matches
from inspect import signature


def reject_unknown(options, factory, *other):
    choices = set(signature(factory).parameters)
    for f in other:
        choices.update(signature(f).parameters)
    for key in options:
        match = get_close_matches(key, sorted(choices), n=1)
        hint = f" Did you mean {match[0]!r}?" if match else ""
        raise TypeError(f"Unknown option {key!r}.{hint}")
