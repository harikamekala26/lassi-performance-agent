#include <cstdint>
#include <vector>

using Matrix = std::vector<int64_t>;

void optimized(
    const Matrix& A,
    Matrix& B,
    int n
) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            B[i * n + j] = A[i * n + j];
        }
    }
}
