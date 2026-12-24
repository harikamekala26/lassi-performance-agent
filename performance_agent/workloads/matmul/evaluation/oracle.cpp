
#include <cstdint>
#include <iostream>
#include <vector>

extern "C" void matmul(
    const int64_t* A,
    const int64_t* B,
    int64_t* C,
    int n
);

bool read_exact(char* p, size_t bytes) {
    if (!bytes) return true;
    std::cin.read(p, bytes);
    return static_cast<size_t>(
        std::cin.gcount()
    ) == bytes;
}

bool write_exact(const char* p, size_t bytes) {
    if (!bytes) return true;
    std::cout.write(p, bytes);
    return static_cast<bool>(std::cout);
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    uint32_t n = 0;

    if (!read_exact(
        reinterpret_cast<char*>(&n), sizeof(n)
    )) return 10;

    if (n > 2048) return 11;

    const size_t count =
        static_cast<size_t>(n) * n;

    const size_t bytes =
        count * sizeof(int64_t);

    // Allocate one element even for zero-sized inputs.
    const size_t allocation = count ? count : 1;

    std::vector<int64_t> A(allocation);
    std::vector<int64_t> B(allocation);
    std::vector<int64_t> C(allocation, -54321);

    if (!read_exact(
        reinterpret_cast<char*>(A.data()), bytes
    )) return 12;

    if (!read_exact(
        reinterpret_cast<char*>(B.data()), bytes
    )) return 13;

    if (std::cin.peek() != EOF) return 14;

    matmul(
        A.data(), B.data(), C.data(),
        static_cast<int>(n)
    );

    if (!write_exact(
        reinterpret_cast<const char*>(C.data()), bytes
    )) return 15;

    if (!write_exact(
        reinterpret_cast<const char*>(A.data()), bytes
    )) return 16;

    if (!write_exact(
        reinterpret_cast<const char*>(B.data()), bytes
    )) return 17;

    std::cout.flush();

    return std::cout ? 0 : 18;
}
