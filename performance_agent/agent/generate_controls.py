import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "workloads" / "transpose" / "candidates"


def generate_candidate(tile, order):
    if tile not in (8, 16, 32, 64):
        raise ValueError("Unsupported tile size")

    if order not in ("ij", "ji"):
        raise ValueError("Unsupported traversal order")

    if order == "ij":
        inner = """
            for (int i = ii; i < i_end; ++i) {
                for (int j = jj; j < j_end; ++j) {
                    B[j * n + i] = A[i * n + j];
                }
            }
"""
    else:
        inner = """
            for (int j = jj; j < j_end; ++j) {
                for (int i = ii; i < i_end; ++i) {
                    B[j * n + i] = A[i * n + j];
                }
            }
"""

    return f"""#include <algorithm>
#include <cstdint>
#include <vector>

using Matrix = std::vector<int64_t>;

void optimized(
    const Matrix& A,
    Matrix& B,
    int n
) {{
    constexpr int TILE = {tile};

    for (int ii = 0; ii < n; ii += TILE) {{
        for (int jj = 0; jj < n; jj += TILE) {{

            const int i_end = std::min(ii + TILE, n);
            const int j_end = std::min(jj + TILE, n);

{inner}
        }}
    }}
}}
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    manifest = []

    for tile in (8, 16, 32, 64):
        for order in ("ij", "ji"):
            name = f"tile{tile}-{order}"
            source = generate_candidate(tile, order)
            path = OUT / f"{name}.cpp"

            with path.open("x") as f:
                f.write(source)

            manifest.append({
                "name": name,
                "tile": tile,
                "order": order,
                "source": path.name,
                "sha256": hashlib.sha256(
                    source.encode()
                ).hexdigest(),
                "origin": "handwritten-template",
            })

            print("CREATED:", path.name)

    with (OUT / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)

    print("TOTAL CANDIDATES:", len(manifest))


if __name__ == "__main__":
    main()
