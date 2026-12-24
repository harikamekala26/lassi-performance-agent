import pytest

from agent.generate_controls import generate_candidate


@pytest.mark.parametrize("tile", [8, 16, 32, 64])
@pytest.mark.parametrize("order", ["ij", "ji"])
def test_candidate_generation(tile, order):
    source = generate_candidate(tile, order)

    assert f"constexpr int TILE = {tile};" in source
    assert "void optimized(" in source
    assert "std::min(ii + TILE, n)" in source
    assert "std::min(jj + TILE, n)" in source
    assert "B[j * n + i] = A[i * n + j]" in source


def test_different_traversal_orders():
    assert generate_candidate(32, "ij") != \
        generate_candidate(32, "ji")


def test_invalid_tile():
    with pytest.raises(ValueError):
        generate_candidate(0, "ij")


def test_invalid_order():
    with pytest.raises(ValueError):
        generate_candidate(32, "invalid")


def test_deterministic_generation():
    assert generate_candidate(32, "ij") == \
        generate_candidate(32, "ij")
