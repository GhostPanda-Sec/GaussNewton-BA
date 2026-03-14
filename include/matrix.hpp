#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <format>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ba {

enum class MatrixError {
    DimensionMismatch,
    SingularMatrix,
    InvalidAccess,
    AllocationFailed
};

class MatrixException : public std::runtime_error {
public:
    explicit MatrixException(const std::string& msg) : std::runtime_error(msg) {}
};

template<typename T>
concept Numeric = std::is_arithmetic_v<T>;

template<Numeric T = double>
class Matrix {
public:
    using value_type = T;
    using size_type = std::size_t;
    using iterator = typename std::vector<T>::iterator;
    using const_iterator = typename std::vector<T>::const_iterator;

private:
    size_type rows_;
    size_type cols_;
    std::vector<T> data_;

public:
    Matrix() noexcept : rows_(0), cols_(0), data_() {}

    Matrix(size_type rows, size_type cols) : rows_(rows), cols_(cols), data_(rows * cols) {
        if (rows > 0 && cols > 0 && data_.size() != rows * cols) {
            throw MatrixException("Failed to allocate matrix memory");
        }
    }

    Matrix(size_type rows, size_type cols, T init_val) : rows_(rows), cols_(cols), data_(rows * cols, init_val) {
        if (rows > 0 && cols > 0 && data_.size() != rows * cols) {
            throw MatrixException("Failed to allocate matrix memory");
        }
    }

    Matrix(std::initializer_list<std::initializer_list<T>> init) {
        rows_ = init.size();
        cols_ = rows_ > 0 ? init.begin()->size() : 0;
        data_.reserve(rows_ * cols_);
        for (const auto& row : init) {
            if (row.size() != cols_) {
                throw MatrixException("Inconsistent row sizes in initializer list");
            }
            for (const auto& val : row) {
                data_.push_back(val);
            }
        }
    }

    [[nodiscard]] constexpr size_type rows() const noexcept { return rows_; }
    [[nodiscard]] constexpr size_type cols() const noexcept { return cols_; }
    [[nodiscard]] constexpr size_type size() const noexcept { return data_.size(); }
    [[nodiscard]] constexpr bool empty() const noexcept { return data_.empty(); }

    [[nodiscard]] T& operator()(size_type row, size_type col) {
        if (row >= rows_ || col >= cols_) {
            throw MatrixException(std::format("Index out of bounds: ({}, {}), matrix size: {}x{}", 
                                              row, col, rows_, cols_));
        }
        return data_[row * cols_ + col];
    }

    [[nodiscard]] const T& operator()(size_type row, size_type col) const {
        if (row >= rows_ || col >= cols_) {
            throw MatrixException(std::format("Index out of bounds: ({}, {}), matrix size: {}x{}", 
                                              row, col, rows_, cols_));
        }
        return data_[row * cols_ + col];
    }

    [[nodiscard]] T& at(size_type idx) {
        if (idx >= data_.size()) {
            throw MatrixException("Linear index out of bounds");
        }
        return data_[idx];
    }

    [[nodiscard]] const T& at(size_type idx) const {
        if (idx >= data_.size()) {
            throw MatrixException("Linear index out of bounds");
        }
        return data_[idx];
    }

    [[nodiscard]] iterator begin() noexcept { return data_.begin(); }
    [[nodiscard]] iterator end() noexcept { return data_.end(); }
    [[nodiscard]] const_iterator begin() const noexcept { return data_.begin(); }
    [[nodiscard]] const_iterator end() const noexcept { return data_.end(); }

    [[nodiscard]] std::span<T> row(size_type row_idx) {
        if (row_idx >= rows_) {
            throw MatrixException("Row index out of bounds");
        }
        return std::span<T>(data_.data() + row_idx * cols_, cols_);
    }

    [[nodiscard]] std::span<const T> row(size_type row_idx) const {
        if (row_idx >= rows_) {
            throw MatrixException("Row index out of bounds");
        }
        return std::span<const T>(data_.data() + row_idx * cols_, cols_);
    }

    void fill(T value) {
        std::ranges::fill(data_, value);
    }

    void setZero() { fill(T{}); }

    void setIdentity() {
        setZero();
        const size_type min_dim = std::min(rows_, cols_);
        for (size_type i = 0; i < min_dim; ++i) {
            (*this)(i, i) = T{1};
        }
    }

    [[nodiscard]] Matrix transpose() const {
        Matrix result(cols_, rows_);
        for (size_type i = 0; i < rows_; ++i) {
            for (size_type j = 0; j < cols_; ++j) {
                result(j, i) = (*this)(i, j);
            }
        }
        return result;
    }

    [[nodiscard]] Matrix operator+(const Matrix& other) const {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            throw MatrixException("Matrix dimensions mismatch for addition");
        }
        Matrix result(rows_, cols_);
        for (size_type i = 0; i < data_.size(); ++i) {
            result.data_[i] = data_[i] + other.data_[i];
        }
        return result;
    }

    [[nodiscard]] Matrix operator-(const Matrix& other) const {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            throw MatrixException("Matrix dimensions mismatch for subtraction");
        }
        Matrix result(rows_, cols_);
        for (size_type i = 0; i < data_.size(); ++i) {
            result.data_[i] = data_[i] - other.data_[i];
        }
        return result;
    }

    [[nodiscard]] Matrix operator*(const Matrix& other) const {
        if (cols_ != other.rows_) {
            throw MatrixException(std::format("Matrix dimensions mismatch for multiplication: {}x{} * {}x{}",
                                              rows_, cols_, other.rows_, other.cols_));
        }
        Matrix result(rows_, other.cols_);
        result.setZero();
        
        for (size_type i = 0; i < rows_; ++i) {
            for (size_type k = 0; k < cols_; ++k) {
                const T aik = (*this)(i, k);
                for (size_type j = 0; j < other.cols_; ++j) {
                    result(i, j) += aik * other(k, j);
                }
            }
        }
        return result;
    }

    [[nodiscard]] Matrix operator*(T scalar) const {
        Matrix result(rows_, cols_);
        for (size_type i = 0; i < data_.size(); ++i) {
            result.data_[i] = data_[i] * scalar;
        }
        return result;
    }

    Matrix& operator+=(const Matrix& other) {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            throw MatrixException("Matrix dimensions mismatch for addition assignment");
        }
        for (size_type i = 0; i < data_.size(); ++i) {
            data_[i] += other.data_[i];
        }
        return *this;
    }

    Matrix& operator-=(const Matrix& other) {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            throw MatrixException("Matrix dimensions mismatch for subtraction assignment");
        }
        for (size_type i = 0; i < data_.size(); ++i) {
            data_[i] -= other.data_[i];
        }
        return *this;
    }

    Matrix& operator*=(T scalar) {
        for (auto& val : data_) {
            val *= scalar;
        }
        return *this;
    }

    [[nodiscard]] T norm() const {
        T sum = T{};
        for (const auto& val : data_) {
            sum += val * val;
        }
        return std::sqrt(sum);
    }

    [[nodiscard]] T squaredNorm() const {
        T sum = T{};
        for (const auto& val : data_) {
            sum += val * val;
        }
        return sum;
    }

    [[nodiscard]] Matrix block(size_type start_row, size_type start_col, 
                                size_type block_rows, size_type block_cols) const {
        if (start_row + block_rows > rows_ || start_col + block_cols > cols_) {
            throw MatrixException("Block extraction out of bounds");
        }
        Matrix result(block_rows, block_cols);
        for (size_type i = 0; i < block_rows; ++i) {
            for (size_type j = 0; j < block_cols; ++j) {
                result(i, j) = (*this)(start_row + i, start_col + j);
            }
        }
        return result;
    }

    void setBlock(size_type start_row, size_type start_col, const Matrix& block) {
        if (start_row + block.rows_ > rows_ || start_col + block.cols_ > cols_) {
            throw MatrixException("Block assignment out of bounds");
        }
        for (size_type i = 0; i < block.rows_; ++i) {
            for (size_type j = 0; j < block.cols_; ++j) {
                (*this)(start_row + i, start_col + j) = block(i, j);
            }
        }
    }

    void addToBlock(size_type start_row, size_type start_col, const Matrix& block) {
        if (start_row + block.rows_ > rows_ || start_col + block.cols_ > cols_) {
            throw MatrixException("Block addition out of bounds");
        }
        for (size_type i = 0; i < block.rows_; ++i) {
            for (size_type j = 0; j < block.cols_; ++j) {
                (*this)(start_row + i, start_col + j) += block(i, j);
            }
        }
    }

    [[nodiscard]] bool isApprox(const Matrix& other, T epsilon = T{1e-6}) const {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            return false;
        }
        for (size_type i = 0; i < data_.size(); ++i) {
            if (std::abs(data_[i] - other.data_[i]) > epsilon) {
                return false;
            }
        }
        return true;
    }

    void print(std::ostream& os = std::cout, const std::string& name = "") const {
        if (!name.empty()) {
            os << name << " = \n";
        }
        os << "[";
        for (size_type i = 0; i < rows_; ++i) {
            if (i > 0) os << " ";
            os << "[";
            for (size_type j = 0; j < cols_; ++j) {
                os << (*this)(i, j);
                if (j < cols_ - 1) os << ", ";
            }
            os << "]";
            if (i < rows_ - 1) os << "\n";
        }
        os << "]\n";
    }
};

template<Numeric T>
[[nodiscard]] Matrix<T> operator*(T scalar, const Matrix<T>& mat) {
    return mat * scalar;
}

template<Numeric T>
[[nodiscard]] Matrix<T> solveLinearSystemLDLT(Matrix<T> A, Matrix<T> b) {
    using size_type = std::size_t;
    const auto n = A.rows();
    if (n != A.cols()) {
        throw MatrixException("Matrix must be square for LDLT decomposition");
    }
    if (b.rows() != n || b.cols() != 1) {
        throw MatrixException("Invalid right-hand side dimensions");
    }

    Matrix<T> L(n, n);
    L.setIdentity();
    std::vector<T> D(n);

    for (size_type i = 0; i < n; ++i) {
        for (size_type j = 0; j <= i; ++j) {
            T sum = A(j, i);
            for (size_type k = 0; k < j; ++k) {
                sum -= L(j, k) * D[k] * L(i, k);
            }
            if (i == j) {
                if (sum <= T{}) {
                    throw MatrixException("Matrix is not positive definite");
                }
                D[i] = sum;
            } else {
                L(i, j) = sum / D[j];
            }
        }
    }

    Matrix<T> y(n, 1);
    for (size_type i = 0; i < n; ++i) {
        T sum = b(i, 0);
        for (size_type j = 0; j < i; ++j) {
            sum -= L(i, j) * y(j, 0);
        }
        y(i, 0) = sum;
    }

    Matrix<T> z(n, 1);
    for (size_type i = 0; i < n; ++i) {
        z(i, 0) = y(i, 0) / D[i];
    }

    Matrix<T> x(n, 1);
    for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
        T sum = z(i, 0);
        for (size_type j = i + 1; j < n; ++j) {
            sum -= L(j, i) * x(j, 0);
        }
        x(i, 0) = sum;
    }

    return x;
}

} // namespace ba
