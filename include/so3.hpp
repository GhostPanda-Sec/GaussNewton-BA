#pragma once

#include "matrix.hpp"
#include <cmath>
#include <numbers>

namespace ba {

class SO3 {
public:
    double rx, ry, rz;

    SO3() noexcept : rx(0.0), ry(0.0), rz(0.0) {}
    SO3(double rx_, double ry_, double rz_) noexcept : rx(rx_), ry(ry_), rz(rz_) {}

    [[nodiscard]] static SO3 fromRotationMatrix(const Matrix<double>& R) {
        if (R.rows() != 3 || R.cols() != 3) {
            throw MatrixException("Rotation matrix must be 3x3");
        }
        
        double rx, ry, rz;
        
        if (std::abs(R(2, 0)) < 0.99999) {
            ry = std::asin(-R(2, 0));
            rx = std::atan2(R(2, 1) / std::cos(ry), R(2, 2) / std::cos(ry));
            rz = std::atan2(R(1, 0) / std::cos(ry), R(0, 0) / std::cos(ry));
        } else {
            ry = (R(2, 0) > 0) ? -std::numbers::pi / 2.0 : std::numbers::pi / 2.0;
            rx = 0.0;
            rz = std::atan2(-R(0, 1), R(1, 1));
        }
        
        return SO3(rx, ry, rz);
    }

    [[nodiscard]] Matrix<double> toRotationMatrix() const {
        Matrix<double> R(3, 3);
        
        const double cx = std::cos(rx), sx = std::sin(rx);
        const double cy = std::cos(ry), sy = std::sin(ry);
        const double cz = std::cos(rz), sz = std::sin(rz);
        
        R(0, 0) = cy * cz;
        R(0, 1) = cx * sz + sx * sy * cz;
        R(0, 2) = sx * sz - cx * sy * cz;
        R(1, 0) = -cy * sz;
        R(1, 1) = cx * cz - sx * sy * sz;
        R(1, 2) = sx * cz + cx * sy * sz;
        R(2, 0) = sy;
        R(2, 1) = -sx * cy;
        R(2, 2) = cx * cy;
        
        return R;
    }

    [[nodiscard]] SO3 operator+(const SO3& other) const {
        return SO3(rx + other.rx, ry + other.ry, rz + other.rz);
    }

    [[nodiscard]] SO3 operator-(const SO3& other) const {
        return SO3(rx - other.rx, ry - other.ry, rz - other.rz);
    }

    SO3& operator+=(const SO3& other) {
        rx += other.rx;
        ry += other.ry;
        rz += other.rz;
        return *this;
    }

    [[nodiscard]] SO3 operator*(double scalar) const {
        return SO3(rx * scalar, ry * scalar, rz * scalar);
    }

    [[nodiscard]] Matrix<double> toVector() const {
        Matrix<double> v(3, 1);
        v(0, 0) = rx;
        v(1, 0) = ry;
        v(2, 0) = rz;
        return v;
    }

    [[nodiscard]] static SO3 fromVector(const Matrix<double>& v) {
        if (v.rows() != 3 || v.cols() != 1) {
            throw MatrixException("SO3 vector must be 3x1");
        }
        return SO3(v(0, 0), v(1, 0), v(2, 0));
    }
};

class SE3 {
public:
    SO3 rotation;
    double tx, ty, tz;

    SE3() noexcept : rotation(), tx(0.0), ty(0.0), tz(0.0) {}
    SE3(const SO3& rot, double tx_, double ty_, double tz_) noexcept 
        : rotation(rot), tx(tx_), ty(ty_), tz(tz_) {}

    [[nodiscard]] Matrix<double> toTransformationMatrix() const {
        Matrix<double> T(4, 4);
        T.setZero();
        
        Matrix<double> R = rotation.toRotationMatrix();
        for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j) {
                T(i, j) = R(i, j);
            }
        }
        
        T(0, 3) = tx;
        T(1, 3) = ty;
        T(2, 3) = tz;
        T(3, 3) = 1.0;
        
        return T;
    }

    [[nodiscard]] static SE3 fromTransformationMatrix(const Matrix<double>& T) {
        if (T.rows() != 4 || T.cols() != 4) {
            throw MatrixException("Transformation matrix must be 4x4");
        }
        
        Matrix<double> R(3, 3);
        for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j) {
                R(i, j) = T(i, j);
            }
        }
        
        SO3 rot = SO3::fromRotationMatrix(R);
        return SE3(rot, T(0, 3), T(1, 3), T(2, 3));
    }

    [[nodiscard]] Matrix<double> transformPoint(const Matrix<double>& point) const {
        if (point.rows() != 3 || point.cols() != 1) {
            throw MatrixException("Point must be 3x1");
        }
        
        Matrix<double> result(3, 1);
        Matrix<double> R = rotation.toRotationMatrix();
        
        result(0, 0) = R(0, 0) * point(0, 0) + R(0, 1) * point(1, 0) + R(0, 2) * point(2, 0) + tx;
        result(1, 0) = R(1, 0) * point(0, 0) + R(1, 1) * point(1, 0) + R(1, 2) * point(2, 0) + ty;
        result(2, 0) = R(2, 0) * point(0, 0) + R(2, 1) * point(1, 0) + R(2, 2) * point(2, 0) + tz;
        
        return result;
    }

    [[nodiscard]] Matrix<double> projectPoint(const Matrix<double>& point, double fx, double fy, double cx, double cy) const {
        Matrix<double> p_cam = transformPoint(point);
        
        if (std::abs(p_cam(2, 0)) < 1e-10) {
            throw MatrixException("Point is at camera center (z=0)");
        }
        
        Matrix<double> uv(2, 1);
        uv(0, 0) = fx * p_cam(0, 0) / p_cam(2, 0) + cx;
        uv(1, 0) = fy * p_cam(1, 0) / p_cam(2, 0) + cy;
        
        return uv;
    }

    [[nodiscard]] Matrix<double> toVector() const {
        Matrix<double> v(6, 1);
        v(0, 0) = rotation.rx;
        v(1, 0) = rotation.ry;
        v(2, 0) = rotation.rz;
        v(3, 0) = tx;
        v(4, 0) = ty;
        v(5, 0) = tz;
        return v;
    }

    [[nodiscard]] static SE3 fromVector(const Matrix<double>& v) {
        if (v.rows() != 6 || v.cols() != 1) {
            throw MatrixException("SE3 vector must be 6x1");
        }
        SO3 rot(v(0, 0), v(1, 0), v(2, 0));
        return SE3(rot, v(3, 0), v(4, 0), v(5, 0));
    }

    [[nodiscard]] SE3 inverse() const {
        Matrix<double> R = rotation.toRotationMatrix();
        Matrix<double> R_T = R.transpose();
        
        Matrix<double> t(3, 1);
        t(0, 0) = tx;
        t(1, 0) = ty;
        t(2, 0) = tz;
        
        Matrix<double> t_inv = R_T * t;
        
        SO3 rot_inv = SO3::fromRotationMatrix(R_T);
        return SE3(rot_inv, -t_inv(0, 0), -t_inv(1, 0), -t_inv(2, 0));
    }
};

} // namespace ba
