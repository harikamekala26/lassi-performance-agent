
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

extern "C" void baseline_matmul(
    const int64_t*, const int64_t*, int64_t*, int
);

extern "C" void matmul(
    const int64_t*, const int64_t*, int64_t*, int
);

using Kernel = void (*)(
    const int64_t*, const int64_t*, int64_t*, int
);

bool read_exact(char* p, size_t bytes) {
    std::cin.read(p, bytes);
    return static_cast<size_t>(
        std::cin.gcount()
    ) == bytes;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    uint32_t n = 0;

    if (!read_exact(
        reinterpret_cast<char*>(&n), sizeof(n)
    )) return 10;

    if (n == 0 || n > 768) return 11;

    const size_t count =
        static_cast<size_t>(n) * n;

    const size_t bytes =
        count * sizeof(int64_t);

    std::vector<int64_t> A(count);
    std::vector<int64_t> B(count);

    if (!read_exact(
        reinterpret_cast<char*>(A.data()), bytes
    )) return 12;

    if (!read_exact(
        reinterpret_cast<char*>(B.data()), bytes
    )) return 13;

    if (std::cin.peek() != EOF) return 14;

    const auto original_A = A;
    const auto original_B = B;

    // Independent dot-product reference.
    std::vector<int64_t> BT(count);
    std::vector<int64_t> expected(count);

    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = 0; j < n; ++j)
            BT[j*n+i] = B[i*n+j];

    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            int64_t sum = 0;

            for (uint32_t k = 0; k < n; ++k)
                sum += A[i*n+k] * BT[j*n+k];

            expected[i*n+j] = sum;
        }
    }

    std::vector<int64_t> C(count);

    auto measure = [&](Kernel fn, double& elapsed) {
        // Reset outside the timed region.
        std::fill(C.begin(), C.end(), -54321);

        auto start =
            std::chrono::steady_clock::now();

        fn(A.data(), B.data(), C.data(), n);

        auto end =
            std::chrono::steady_clock::now();

        elapsed =
            std::chrono::duration<double>(
                end - start
            ).count();

        return C == expected
            && A == original_A
            && B == original_B;
    };

    double baseline_time = 0;
    double candidate_time = 0;

    // Two warmups for each implementation.
    for (int i = 0; i < 2; ++i) {
        if (!measure(
            baseline_matmul, baseline_time
        )) return 20;

        if (!measure(
            matmul, candidate_time
        )) return 21;
    }

    std::cout << std::setprecision(17);

    // Alternate execution order to reduce bias.
    for (int i = 0; i < 10; ++i) {

        if (i % 2 == 0) {
            if (!measure(
                baseline_matmul, baseline_time
            )) return 22;

            if (!measure(
                matmul, candidate_time
            )) return 23;
        } else {
            if (!measure(
                matmul, candidate_time
            )) return 24;

            if (!measure(
                baseline_matmul, baseline_time
            )) return 25;
        }

        std::cout
            << i << ","
            << baseline_time << ","
            << candidate_time << "\n";
    }

    return 0;
}
