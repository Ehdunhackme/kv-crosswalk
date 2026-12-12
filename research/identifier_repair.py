"""Opt into query-local refresh only for distinctive structured keys."""

import re

from research.anchor_repair import anchor, refresh


def should_refresh(document, question):
    span = anchor(document, question)
    if span is None:
        return False
    term = document[slice(*span)]
    return (any(ch.isdigit() for ch in term) and any(ch.isalpha() for ch in term)
            or bool(re.search(r'\w[-./:_]\w', term)))


def refresh_identifier(runner, prefix, document, question, budget=128):
    """Modify only a request-local prefix. Abstention preserves the joint map."""
    if not should_refresh(document, question):
        return None
    return refresh(runner, prefix, document, question, budget)
