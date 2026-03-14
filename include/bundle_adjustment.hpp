#pragma once

#include "matrix.hpp"
#include "so3.hpp"
#include <algorithm>
#include <chrono>
#include <expected>
#include <format>
#include <functional>
#include <iostream>
#include <optional>
#include <ranges>
#include <string>
#include <vector>

namespace ba {

struct Camera {
    double fx, fy, cx, cy;
    
    Camera() noexcept : fx(0.0), fy(0.0), cx(0.0), cy(0.0) {}
    Camera(double fx_, double fy_, double cx_, double cy_) noexcept 
        : fx(fx_), fy(fy_), cx(cx_), cy(cy_) {}
};

struct Observation {
    size_t camera_idx;
    size_t point_idx;
    double u, v;
    
    Observation(size_t cam_idx, size_t pt_idx, double u_, double v_) noexcept
        : camera_idx(cam_idx), point_idx(pt_idx), u(u_), v(v_) {}
};

struct BAState {
    std::vector<SE3> camera_poses;
    std::vector<Matrix<double>> points_3d;
    Camera camera_intrinsics;
    
    [[nodiscard]] size_t numCameras() const noexcept { return camera_poses.size(); }
    [[nodiscard]] size_t numPoints() const noexcept { return points_3d.size(); }
    [[nodiscard]] size_t numParameters() const noexcept { 
        return camera_poses.size() * 6 + points_3d.size() * 3; 
    }
};

struct OptimizationOptions {
    size_t max_iterations = 50;
    double convergence_threshold = 1e-6;
    double initial_lambda = 1e-4;
    double lambda_factor = 10.0;
    bool verbose = true;
    bool use_dogleg = false;
    double gradient_tolerance = 1e-10;
};

struct OptimizationResult {
    bool converged;
    size_t iterations;
    double final_cost;
    double initial_cost;
    std::chrono::milliseconds duration;
    std::string termination_reason;
};

class BundleAdjustment {
public:
    explicit BundleAdjustment(const OptimizationOptions& options = {}) 
        : options_(options) {}

    [[nodiscard]] OptimizationResult optimize(BAState& state, 
                                               const std::vector<Observation>& observations) {
        auto start_time = std::chrono::steady_clock::now();
        
        const size_t num_obs = observations.size();
        
        if (num_obs == 0) {
            return {.converged = false, .iterations = 0, .final_cost = 0.0, 
                    .initial_cost = 0.0, .duration = std::chrono::milliseconds(0),
                    .termination_reason = "No observations provided"};
        }
        
        double lambda = options_.initial_lambda;
        double prev_cost = computeTotalCost(state, observations);
        const double initial_cost = prev_cost;
        
        if (options_.verbose) {
            std::cout << std::format("Initial cost: {:.6f}\n", prev_cost);
        }
        
        for (size_t iter = 0; iter < options_.max_iterations; ++iter) {
            auto [jacobian, residuals] = computeJacobianAndResiduals(state, observations);
            
            double gradient_norm = computeGradientNorm(jacobian, residuals);
            if (gradient_norm < options_.gradient_tolerance) {
                auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start_time);
                return {.converged = true, .iterations = iter, .final_cost = prev_cost,
                        .initial_cost = initial_cost, .duration = duration,
                        .termination_reason = "Gradient tolerance reached"};
            }
            
            auto H = computeHessianApproximation(jacobian);
            auto b = computeGradientVector(jacobian, residuals);
            
            bool step_accepted = false;
            size_t inner_iter = 0;
            const size_t max_inner_iter = 10;
            
            while (!step_accepted && inner_iter < max_inner_iter) {
                auto H_damped = applyDamping(H, lambda);
                
                auto delta_opt = solveLinearSystem(H_damped, b);
                if (!delta_opt.has_value()) {
                    lambda *= options_.lambda_factor;
                    ++inner_iter;
                    continue;
                }
                
                auto delta = delta_opt.value();
                BAState new_state = applyDelta(state, delta);
                
                double new_cost = computeTotalCost(new_state, observations);
                
                if (new_cost < prev_cost) {
                    state = std::move(new_state);
                    prev_cost = new_cost;
                    lambda /= options_.lambda_factor;
                    step_accepted = true;
                    
                    if (options_.verbose && iter % 5 == 0) {
                        std::cout << std::format("Iter {}: cost = {:.6f}, lambda = {:.2e}\n", 
                                                  iter, prev_cost, lambda);
                    }
                } else {
                    lambda *= options_.lambda_factor;
                    ++inner_iter;
                }
            }
            
            if (!step_accepted) {
                auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start_time);
                return {.converged = false, .iterations = iter, .final_cost = prev_cost,
                        .initial_cost = initial_cost, .duration = duration,
                        .termination_reason = "Failed to find valid step"};
            }
            
            if (std::abs(prev_cost - initial_cost) / initial_cost < options_.convergence_threshold 
                && iter > 5) {
                auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start_time);
                return {.converged = true, .iterations = iter + 1, .final_cost = prev_cost,
                        .initial_cost = initial_cost, .duration = duration,
                        .termination_reason = "Convergence threshold reached"};
            }
        }
        
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start_time);
        return {.converged = false, .iterations = options_.max_iterations, .final_cost = prev_cost,
                .initial_cost = initial_cost, .duration = duration,
                .termination_reason = "Maximum iterations reached"};
    }

private:
    OptimizationOptions options_;

    [[nodiscard]] double computeTotalCost(const BAState& state, 
                                          const std::vector<Observation>& observations) const {
        double total_cost = 0.0;
        
        for (const auto& obs : observations) {
            const auto& pose = state.camera_poses[obs.camera_idx];
            const auto& point = state.points_3d[obs.point_idx];
            
            try {
                auto projected = pose.projectPoint(point, state.camera_intrinsics.fx,
                                                   state.camera_intrinsics.fy,
                                                   state.camera_intrinsics.cx,
                                                   state.camera_intrinsics.cy);
                
                double du = projected(0, 0) - obs.u;
                double dv = projected(1, 0) - obs.v;
                total_cost += du * du + dv * dv;
            } catch (const MatrixException&) {
                total_cost += 1e6;
            }
        }
        
        return total_cost;
    }

    [[nodiscard]] std::pair<Matrix<double>, Matrix<double>> 
    computeJacobianAndResiduals(const BAState& state, 
                                 const std::vector<Observation>& observations) const {
        const size_t num_obs = observations.size();
        const size_t num_params = state.numParameters();
        
        Matrix<double> jacobian(num_obs * 2, num_params);
        jacobian.setZero();
        Matrix<double> residuals(num_obs * 2, 1);
        
        const size_t num_cams = state.numCameras();
        
        for (size_t obs_idx = 0; obs_idx < num_obs; ++obs_idx) {
            const auto& obs = observations[obs_idx];
            const auto& pose = state.camera_poses[obs.camera_idx];
            const auto& point = state.points_3d[obs.point_idx];
            
            const size_t cam_param_idx = obs.camera_idx * 6;
            const size_t pt_param_idx = num_cams * 6 + obs.point_idx * 3;
            
            try {
                auto [jacobian_cam, jacobian_point, residual] = 
                    computeObservationJacobian(pose, point, state.camera_intrinsics, obs);
                
                for (size_t i = 0; i < 2; ++i) {
                    for (size_t j = 0; j < 6; ++j) {
                        jacobian(obs_idx * 2 + i, cam_param_idx + j) = jacobian_cam(i, j);
                    }
                    for (size_t j = 0; j < 3; ++j) {
                        jacobian(obs_idx * 2 + i, pt_param_idx + j) = jacobian_point(i, j);
                    }
                    residuals(obs_idx * 2 + i, 0) = residual(i, 0);
                }
            } catch (const MatrixException&) {
                residuals(obs_idx * 2, 0) = 1e3;
                residuals(obs_idx * 2 + 1, 0) = 1e3;
            }
        }
        
        return {jacobian, residuals};
    }

    [[nodiscard]] std::tuple<Matrix<double>, Matrix<double>, Matrix<double>>
    computeObservationJacobian(const SE3& pose, const Matrix<double>& point,
                               const Camera& cam, const Observation& obs) const {
        const double eps = 1e-7;
        
        Matrix<double> jacobian_cam(2, 6);
        Matrix<double> jacobian_point(2, 3);
        
        auto projected = pose.projectPoint(point, cam.fx, cam.fy, cam.cx, cam.cy);
        Matrix<double> residual(2, 1);
        residual(0, 0) = projected(0, 0) - obs.u;
        residual(1, 0) = projected(1, 0) - obs.v;
        
        for (size_t i = 0; i < 6; ++i) {
            SE3 pose_plus = pose;
            if (i < 3) {
                pose_plus.rotation.rx += (i == 0) ? eps : 0;
                pose_plus.rotation.ry += (i == 1) ? eps : 0;
                pose_plus.rotation.rz += (i == 2) ? eps : 0;
            } else {
                pose_plus.tx += (i == 3) ? eps : 0;
                pose_plus.ty += (i == 4) ? eps : 0;
                pose_plus.tz += (i == 5) ? eps : 0;
            }
            
            auto proj_plus = pose_plus.projectPoint(point, cam.fx, cam.fy, cam.cx, cam.cy);
            jacobian_cam(0, i) = (proj_plus(0, 0) - projected(0, 0)) / eps;
            jacobian_cam(1, i) = (proj_plus(1, 0) - projected(1, 0)) / eps;
        }
        
        for (size_t i = 0; i < 3; ++i) {
            auto point_plus = point;
            point_plus(i, 0) += eps;
            
            auto proj_plus = pose.projectPoint(point_plus, cam.fx, cam.fy, cam.cx, cam.cy);
            jacobian_point(0, i) = (proj_plus(0, 0) - projected(0, 0)) / eps;
            jacobian_point(1, i) = (proj_plus(1, 0) - projected(1, 0)) / eps;
        }
        
        return {jacobian_cam, jacobian_point, residual};
    }

    [[nodiscard]] Matrix<double> computeHessianApproximation(const Matrix<double>& jacobian) const {
        const size_t n = jacobian.cols();
        Matrix<double> H(n, n);
        H.setZero();
        
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double sum = 0.0;
                for (size_t k = 0; k < jacobian.rows(); ++k) {
                    sum += jacobian(k, i) * jacobian(k, j);
                }
                H(i, j) = sum;
                if (i != j) {
                    H(j, i) = sum;
                }
            }
        }
        
        return H;
    }

    [[nodiscard]] Matrix<double> computeGradientVector(const Matrix<double>& jacobian,
                                                        const Matrix<double>& residuals) const {
        const size_t n = jacobian.cols();
        Matrix<double> b(n, 1);
        
        for (size_t i = 0; i < n; ++i) {
            double sum = 0.0;
            for (size_t k = 0; k < jacobian.rows(); ++k) {
                sum += jacobian(k, i) * residuals(k, 0);
            }
            b(i, 0) = -sum;
        }
        
        return b;
    }

    [[nodiscard]] double computeGradientNorm(const Matrix<double>& jacobian,
                                              const Matrix<double>& residuals) const {
        auto gradient = computeGradientVector(jacobian, residuals);
        return gradient.norm();
    }

    [[nodiscard]] Matrix<double> applyDamping(Matrix<double> H, double lambda) const {
        const size_t n = H.rows();
        for (size_t i = 0; i < n; ++i) {
            H(i, i) += lambda;
        }
        return H;
    }

    [[nodiscard]] std::optional<Matrix<double>> solveLinearSystem(const Matrix<double>& H,
                                                                   const Matrix<double>& b) const {
        try {
            return solveLinearSystemLDLT(H, b);
        } catch (const MatrixException&) {
            return std::nullopt;
        }
    }

    [[nodiscard]] BAState applyDelta(const BAState& state, const Matrix<double>& delta) const {
        BAState new_state = state;
        const size_t num_cams = state.numCameras();
        
        for (size_t i = 0; i < num_cams; ++i) {
            new_state.camera_poses[i].rotation.rx += delta(i * 6 + 0, 0);
            new_state.camera_poses[i].rotation.ry += delta(i * 6 + 1, 0);
            new_state.camera_poses[i].rotation.rz += delta(i * 6 + 2, 0);
            new_state.camera_poses[i].tx += delta(i * 6 + 3, 0);
            new_state.camera_poses[i].ty += delta(i * 6 + 4, 0);
            new_state.camera_poses[i].tz += delta(i * 6 + 5, 0);
        }
        
        for (size_t i = 0; i < state.numPoints(); ++i) {
            new_state.points_3d[i](0, 0) += delta(num_cams * 6 + i * 3 + 0, 0);
            new_state.points_3d[i](1, 0) += delta(num_cams * 6 + i * 3 + 1, 0);
            new_state.points_3d[i](2, 0) += delta(num_cams * 6 + i * 3 + 2, 0);
        }
        
        return new_state;
    }
};

} // namespace ba
