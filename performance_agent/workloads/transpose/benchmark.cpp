#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using Matrix = std::vector<int64_t>;
using Clock = std::chrono::steady_clock;

void baseline(const Matrix&, Matrix&, int);
void optimized(const Matrix&, Matrix&, int);

int main() {
    constexpr int N = 2048;
    constexpr int WARMUPS = 2;
    constexpr int REPEATS = 10;

    const size_t count = static_cast<size_t>(N) * N;

    Matrix A(count);
    Matrix B(count, 12345);
    Matrix C(count, -54321);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int64_t> dist(-100, 100);

    for (auto& value : A) {
        value = dist(rng);
    }

    const Matrix original = A;

    auto measure = [&](auto function, Matrix& output) {
        auto start = Clock::now();

        function(A, output, N);

        auto end = Clock::now();

        return std::chrono::duration<double>(
            end - start
        ).count();
    };

    auto correct = [&](const Matrix& output) {
        if (A != original) return false;

        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (output[j * N + i] !=
                    original[i * N + j]) {
                    return false;
                }
            }
        }

        return true;
    };

    baseline(A, B, N);
    optimized(A, C, N);

    if (!correct(B) || !correct(C)) {
        std::cerr << "Initial correctness failed\n";
        return 1;
    }

    std::cout << "INITIAL_CORRECTNESS,PASS\n";

    for (int i = 0; i < WARMUPS; ++i) {
        baseline(A, B, N);
        optimized(A, C, N);
    }

    std::cout
        << "trial,baseline_s,optimized_s,correct\n";

    std::cout << std::fixed << std::setprecision(9);

    for (int trial = 1; trial <= REPEATS; ++trial) {
        double baseline_time;
        double optimized_time;

        std::fill(B.begin(), B.end(), 12345);
        std::fill(C.begin(), C.end(), -54321);

        if (trial % 2 == 1) {
            baseline_time = measure(baseline, B);
            optimized_time = measure(optimized, C);
        } else {
            optimized_time = measure(optimized, C);
            baseline_time = measure(baseline, B);
        }

        const bool ok = correct(B) && correct(C);

        std::cout
            << trial << ","
            << baseline_time << ","
            << optimized_time << ","
            << (ok ? "PASS" : "FAIL")
            << "\n";

        if (!ok) return 1;
    }

    if (!correct(B) || !correct(C)) {
        return 1;
    }

    std::cout << "FINAL_CORRECTNESS,PASS\n";

    return 0;
}
