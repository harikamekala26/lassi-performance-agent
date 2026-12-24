#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using Matrix = std::vector<int64_t>;

void baseline(const Matrix&, Matrix&, int);
void optimized(const Matrix&, Matrix&, int);

int main() {
    const std::vector<int> sizes = {
        0, 1, 2, 3, 7, 16, 31, 64,
        127, 256, 512, 2048
    };

    const std::vector<int> seeds = {
        42, 7, 21, 99
    };

    const std::vector<std::string> patterns = {
        "random",
        "zero",
        "identity",
        "negative",
        "asymmetric"
    };

    int passed = 0;
    int failed = 0;
    uint64_t elements_checked = 0;

    std::cout << "size,seed,pattern,status\n";

    for (int n : sizes) {
        for (int seed : seeds) {
            for (const auto& pattern : patterns) {

                const size_t count =
                    static_cast<size_t>(n) * n;

                Matrix A(count);
                Matrix expected(count, 12345);
                Matrix actual(count, -54321);

                std::mt19937 rng(seed);

                std::uniform_int_distribution<int64_t>
                    dist(-100, 100);

                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {

                        const size_t k =
                            static_cast<size_t>(i) * n + j;

                        if (pattern == "random") {
                            A[k] = dist(rng);
                        } else if (pattern == "zero") {
                            A[k] = 0;
                        } else if (pattern == "identity") {
                            A[k] = (i == j) ? 1 : 0;
                        } else if (pattern == "negative") {
                            A[k] = -1 -
                                static_cast<int64_t>(rng() % 100);
                        } else {
                            A[k] = static_cast<int64_t>(k);
                        }
                    }
                }

                const Matrix original = A;

                baseline(A, expected, n);

                bool baseline_ok = (A == original);

                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {
                        if (expected[j * n + i] !=
                            original[i * n + j]) {
                            baseline_ok = false;
                        }
                    }
                }

                if (!baseline_ok) {
                    std::cerr << "Invalid baseline\n";
                    return 2;
                }

                optimized(A, actual, n);

                const bool ok =
                    actual == expected &&
                    A == original;

                if (ok) {
                    ++passed;
                } else {
                    ++failed;
                }

                elements_checked += count;

                std::cout
                    << n << ","
                    << seed << ","
                    << pattern << ","
                    << (ok ? "PASS" : "FAIL")
                    << "\n";
            }
        }
    }

    std::cout << "TOTAL_PASSED," << passed << "\n";
    std::cout << "TOTAL_FAILED," << failed << "\n";
    std::cout << "ELEMENTS_CHECKED,"
              << elements_checked << "\n";

    return failed == 0 ? 0 : 1;
}
