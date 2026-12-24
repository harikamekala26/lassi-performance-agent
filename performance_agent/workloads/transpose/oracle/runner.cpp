#include <cstdint>
#include <iostream>
#include <vector>

using Matrix = std::vector<int64_t>;

void optimized(
    const Matrix& A,
    Matrix& B,
    int n
);

constexpr uint32_t MAX_SIZE = 2048;

bool read_exact(char* destination, size_t bytes) {
    if (bytes == 0) return true;

    std::cin.read(
        destination,
        static_cast<std::streamsize>(bytes)
    );

    return static_cast<size_t>(
        std::cin.gcount()
    ) == bytes;
}

bool write_exact(const char* source, size_t bytes) {
    if (bytes == 0) return true;

    std::cout.write(
        source,
        static_cast<std::streamsize>(bytes)
    );

    return static_cast<bool>(std::cout);
}

int main() {

    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    uint32_t n = 0;

    if (!read_exact(
        reinterpret_cast<char*>(&n),
        sizeof(n)
    )) {
        std::cerr << "Missing matrix dimension\n";
        return 10;
    }

    if (n > MAX_SIZE) {
        std::cerr << "Invalid matrix dimension\n";
        return 11;
    }

    const size_t count =
        static_cast<size_t>(n) * n;

    const size_t bytes =
        count * sizeof(int64_t);

    Matrix A(count);
    Matrix B(count, -54321);

    if (!read_exact(
        reinterpret_cast<char*>(A.data()),
        bytes
    )) {
        std::cerr << "Incomplete matrix input\n";
        return 12;
    }

    if (std::cin.peek() != EOF) {
        std::cerr << "Unexpected trailing input\n";
        return 13;
    }

    optimized(A, B, static_cast<int>(n));

    if (A.size() != count || B.size() != count) {
        std::cerr << "Matrix shape changed\n";
        return 14;
    }

    if (!write_exact(
        reinterpret_cast<const char*>(B.data()),
        bytes
    )) {
        return 15;
    }

    if (!write_exact(
        reinterpret_cast<const char*>(A.data()),
        bytes
    )) {
        return 16;
    }

    std::cout.flush();

    return std::cout ? 0 : 17;
}
