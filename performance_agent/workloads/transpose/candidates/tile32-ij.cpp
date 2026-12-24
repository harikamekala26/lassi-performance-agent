#include <algorithm>
#include <cstdint>
#include <vector>

using Matrix = std::vector<int64_t>;

void optimized(
    const Matrix& A,
    Matrix& B,
    int n
) {
    constexpr int TILE = 32;

    for (int ii = 0; ii < n; ii += TILE) {
        for (int jj = 0; jj < n; jj += TILE) {

            const int i_end = std::min(ii + TILE, n);
            const int j_end = std::min(jj + TILE, n);


            for (int i = ii; i < i_end; ++i) {
                for (int j = jj; j < j_end; ++j) {
                    B[j * n + i] = A[i * n + j];
                }
            }

        }
    }
}
