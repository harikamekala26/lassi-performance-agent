#include <cstdint>
#include <vector>

using Matrix = std::vector<int64_t>;

void baseline(
    const Matrix& A,
    Matrix& B,
    int n
) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            B[j * n + i] = A[i * n + j];
        }
    }
}
