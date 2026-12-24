
"""Conservative C++ token fingerprinting."""

import hashlib
import json
import re

TOKEN_PATTERN = re.compile(
    r'//[^\n]*'
    r'|/\*[\s\S]*?\*/'
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
    r'|[A-Za-z_][A-Za-z_0-9]*'
    r'|[0-9][A-Za-z_0-9.]*'
    r'|::|->|\+\+|--|<<|>>'
    r'|<=|>=|==|!=|&&|\|\|'
    r'|\+=|-=|\*=|/=|%=|&=|\|=|\^='
    r'|[^\s]'
)


def normalized_tokens(source):

    if not isinstance(source, str):
        raise TypeError("Source must be text")

    # Preserve preprocessor line boundaries.
    # This is a conservative lexical fingerprint,
    # not a proof of semantic equivalence.

    source = source.replace("\r\n", "\n")

    source = re.sub(
        r"(?m)^([ \t]*#[^\n]*)$",
        r"\1 __PREPROCESSOR_END__",
        source,
    )

    return tuple(
        token
        for token in TOKEN_PATTERN.findall(source)
        if not token.startswith("//")
        and not token.startswith("/*")
    )


def fingerprint(source):

    tokens = normalized_tokens(source)

    return hashlib.sha256(
        json.dumps(tokens).encode()
    ).hexdigest()


def find_duplicate(source, known_sources):

    target = fingerprint(source)

    for name, known in known_sources.items():

        if fingerprint(known) == target:
            return name

    return None
