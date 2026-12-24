import hashlib
import re

from pathlib import Path

from agent.target_profile import get_target


MAX_SOURCE_BYTES = 256 * 1024


PORTABLE_HEADERS = frozenset({
    "algorithm",
    "array",
    "cassert",
    "cmath",
    "cstddef",
    "cstdint",
    "cstring",
    "limits",
    "numeric",
    "type_traits",
    "utility",
    "vector",
})


X86_HEADERS = frozenset({
    "immintrin.h",
    "xmmintrin.h",
    "emmintrin.h",
    "pmmintrin.h",
    "tmmintrin.h",
    "smmintrin.h",
    "nmmintrin.h",
    "avxintrin.h",
    "avx2intrin.h",
    "x86intrin.h",
    "mmintrin.h",
})


ARM_HEADERS = frozenset({
    "arm_neon.h",
    "arm_sve.h",
    "arm_acle.h",
})


def remove_comments(source):

    pattern = re.compile(
        r'"(?:\\.|[^"\\])*"'
        r"|'(?:\\.|[^'\\])*'"
        r"|//[^\n]*"
        r"|/\*[\s\S]*?\*/"
    )

    def replace(match):

        value = match.group(0)

        if value.startswith(("//", "/*")):

            return "".join(
                "\n" if c == "\n" else " "
                for c in value
            )

        return value

    return pattern.sub(replace, source)


def mask_literals(source):

    pattern = re.compile(
        r'"(?:\\.|[^"\\])*"'
        r"|'(?:\\.|[^'\\])*'"
    )

    return pattern.sub(
        lambda match: "".join(
            "\n" if c == "\n" else " "
            for c in match.group(0)
        ),
        source,
    )


def inspect_source(source, target=None):

    if target is None:
        target = get_target()

    if not isinstance(source, str):
        raise ValueError("Source must be text")

    if not source.strip():
        raise ValueError("Empty candidate source")

    content = source.encode("utf-8")

    if len(content) > MAX_SOURCE_BYTES:
        raise ValueError("Candidate exceeds source limit")

    findings = []

    def add(category, evidence, line, description):

        findings.append({
            "category": category,
            "severity": "blocking",
            "evidence": evidence,
            "line": line,
            "description": description,
        })

    cleaned = remove_comments(source)

    code = mask_literals(cleaned)

    if "\x00" in source:

        add(
            "invalid_source_character",
            "NUL",
            1,
            "NUL characters are prohibited.",
        )

    for match in re.finditer(
        r'(?m)^\s*#\s*include\s*([<"])([^>"\n]+)[>"]',
        cleaned,
    ):

        delimiter = match.group(1)

        header = match.group(2)

        line = cleaned.count(
            "\n", 0, match.start(2)
        ) + 1

        if header in X86_HEADERS:

            if target.architecture != "x86_64":

                add(
                    "architecture_mismatch",
                    header,
                    line,
                    "x86 header incompatible with target.",
                )

            if not target.allow_intrinsics:

                add(
                    "prohibited_intrinsics",
                    header,
                    line,
                    "Architecture intrinsics are prohibited.",
                )

        elif header in ARM_HEADERS:

            if target.architecture != "aarch64":

                add(
                    "architecture_mismatch",
                    header,
                    line,
                    "ARM header incompatible with target.",
                )

            if not target.allow_intrinsics:

                add(
                    "prohibited_intrinsics",
                    header,
                    line,
                    "Architecture intrinsics are prohibited.",
                )

        elif (
            delimiter == '"'
            or header not in PORTABLE_HEADERS
        ):

            add(
                "unsupported_header",
                header,
                line,
                "Header is outside the supported policy.",
            )

    patterns = []

    if not target.allow_intrinsics:

        patterns.extend([
            (
                "prohibited_intrinsics",
                r"\b_mm(?:256|512)?_[A-Za-z0-9_]+\b",
                "x86 SIMD intrinsic detected.",
            ),
            (
                "prohibited_intrinsics",
                r"\b__m(?:64|128|256|512)[A-Za-z0-9_]*\b",
                "x86 SIMD type detected.",
            ),
            (
                "prohibited_intrinsics",
                r"\b__builtin_(?:ia32|arm|aarch64|neon)"
                r"[A-Za-z0-9_]*\b",
                "Architecture builtin detected.",
            ),
            (
                "prohibited_intrinsics",
                r"\b(?:vld1|vst1|vadd|vsub|vmul|vtrn|vzip|vuzp)"
                r"q?_[A-Za-z0-9_]+\b",
                "ARM NEON intrinsic detected.",
            ),
        ])

    if not target.allow_inline_assembly:

        patterns.append((
            "prohibited_inline_assembly",
            r"\b(?:asm|__asm|__asm__)\b",
            "Inline assembly is prohibited.",
        ))

    patterns.extend([
        (
            "prohibited_entrypoint",
            r"\bmain\s*\(",
            "Candidate must not define main.",
        ),
        (
            "prohibited_operation",
            r"\b(?:system|popen|fork|execve|"
            r"socket|connect|fopen|freopen|"
            r"ifstream|ofstream|fstream)\s*\(",
            "Known prohibited external operation.",
        ),
        (
            "prohibited_parallelism",
            r"(?m)^\s*#\s*pragma\s+omp\b",
            "OpenMP is outside single-threaded policy.",
        ),
        (
            "prohibited_compiler_directive",
            r"(?m)^\s*#\s*pragma\s+GCC\b",
            "Candidate-specific GCC directives prohibited.",
        ),
    ])

    for category, pattern, description in patterns:

        for match in re.finditer(pattern, code):

            line = code.count(
                "\n", 0, match.start()
            ) + 1

            add(
                category,
                match.group(0).strip(),
                line,
                description,
            )

    if not re.search(
        r"\bvoid\s+optimized\s*\(",
        code,
    ):

        add(
            "missing_entrypoint",
            "void optimized",
            1,
            "Required optimization entrypoint missing.",
        )

    findings.sort(
        key=lambda item: (
            item["line"],
            item["category"],
        )
    )

    passed = not findings

    return {
        "status": (
            "passed"
            if passed
            else "rejected_preflight"
        ),
        "passed": passed,
        "candidate_sha256": hashlib.sha256(
            content
        ).hexdigest(),
        "source_bytes": len(content),
        "target": target.to_dict(),
        "review_origin": "automated-static-preflight",
        "analysis_method": "lexical-policy-check",
        "findings": findings,
        "blocking_findings": len(findings),
        "compiled": False,
        "executed": False,
        "correctness_verified": False,
        "execution_authorized": False,
        "security_proof": False,
    }


def inspect_candidate(
    candidate_path,
    expected_sha256,
    target=None,
):

    candidate = Path(candidate_path)

    if candidate.is_symlink():
        raise ValueError("Candidate symlink rejected")

    if not candidate.is_file():
        raise ValueError("Candidate file missing")

    if candidate.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError("Candidate exceeds source limit")

    content = candidate.read_bytes()

    actual = hashlib.sha256(
        content
    ).hexdigest()

    if actual != expected_sha256:
        raise ValueError("Candidate hash mismatch")

    result = inspect_source(
        content.decode("utf-8"),
        target=target,
    )

    if result["candidate_sha256"] != actual:
        raise ValueError("Source identity mismatch")

    return result
