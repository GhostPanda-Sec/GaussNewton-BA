#include "bundle_adjustment.hpp"
#include <iostream>
#include <format>
#include <random>

using namespace ba;

void printUsage(const char* program_name) {
    std::cout << std::format("Usage: {} [options]\n", program_name);
    std::cout << "Options:\n";
    std::cout << "  --demo          Run demo with synthetic data\n";
    std::cout << "  --test          Run unit tests\n";
    std::cout << "  --help          Show this help message\n";
}

BAState createSyntheticScene(size_t num_cameras, size_t num_points, 
                              const Camera& camera) {
    BAState state;
    state.camera_intrinsics = camera;
    
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> angle_dist(-0.2, 0.2);
    std::uniform_real_distribution<double> pos_dist(-2.0, 2.0);
    std::uniform_real_distribution<double> point_dist(-5.0, 5.0);
    
    for (size_t i = 0; i < num_cameras; ++i) {
        SO3 rot(angle_dist(gen), angle_dist(gen), angle_dist(gen));
        double tx = pos_dist(gen);
        double ty = pos_dist(gen);
        double tz = 5.0 + pos_dist(gen) * 0.5;
        state.camera_poses.emplace_back(rot, tx, ty, tz);
    }
    
    for (size_t i = 0; i < num_points; ++i) {
        Matrix<double> point(3, 1);
        point(0, 0) = point_dist(gen);
        point(1, 0) = point_dist(gen);
        point(2, 0) = point_dist(gen) + 8.0;
        state.points_3d.push_back(point);
    }
    
    return state;
}

std::vector<Observation> generateObservations(const BAState& state, 
                                               double noise_std = 1.0) {
    std::vector<Observation> observations;
    std::mt19937 gen(123);
    std::normal_distribution<double> noise(0.0, noise_std);
    
    for (size_t cam_idx = 0; cam_idx < state.numCameras(); ++cam_idx) {
        for (size_t pt_idx = 0; pt_idx < state.numPoints(); ++pt_idx) {
            try {
                auto projected = state.camera_poses[cam_idx].projectPoint(
                    state.points_3d[pt_idx],
                    state.camera_intrinsics.fx,
                    state.camera_intrinsics.fy,
                    state.camera_intrinsics.cx,
                    state.camera_intrinsics.cy
                );
                
                double u = projected(0, 0) + noise(gen);
                double v = projected(1, 0) + noise(gen);
                
                if (u > 0 && u < 2 * state.camera_intrinsics.cx &&
                    v > 0 && v < 2 * state.camera_intrinsics.cy) {
                    observations.emplace_back(cam_idx, pt_idx, u, v);
                }
            } catch (const MatrixException&) {
                // Point not visible in this camera
            }
        }
    }
    
    return observations;
}

void addNoiseToState(BAState& state, double rotation_noise = 0.05, 
                     double translation_noise = 0.2, double point_noise = 0.3) {
    std::mt19937 gen(456);
    std::normal_distribution<double> rot_noise(0.0, rotation_noise);
    std::normal_distribution<double> trans_noise(0.0, translation_noise);
    std::normal_distribution<double> pt_noise(0.0, point_noise);
    
    for (auto& pose : state.camera_poses) {
        pose.rotation.rx += rot_noise(gen);
        pose.rotation.ry += rot_noise(gen);
        pose.rotation.rz += rot_noise(gen);
        pose.tx += trans_noise(gen);
        pose.ty += trans_noise(gen);
        pose.tz += trans_noise(gen);
    }
    
    for (auto& point : state.points_3d) {
        point(0, 0) += pt_noise(gen);
        point(1, 0) += pt_noise(gen);
        point(2, 0) += pt_noise(gen);
    }
}

int runDemo() {
    std::cout << "=== Bundle Adjustment Demo ===\n\n";
    
    const size_t num_cameras = 4;
    const size_t num_points = 20;
    
    Camera camera(800.0, 800.0, 320.0, 240.0);
    
    std::cout << std::format("Creating synthetic scene with {} cameras and {} points...\n", 
                              num_cameras, num_points);
    
    BAState ground_truth = createSyntheticScene(num_cameras, num_points, camera);
    std::vector<Observation> observations = generateObservations(ground_truth, 1.0);
    
    std::cout << std::format("Generated {} observations\n", observations.size());
    
    BAState estimated = ground_truth;
    addNoiseToState(estimated, 0.02, 0.1, 0.1);
    
    std::cout << "\nGround truth camera 0 pose:\n";
    std::cout << std::format("  Rotation: ({:.4f}, {:.4f}, {:.4f})\n",
                              ground_truth.camera_poses[0].rotation.rx,
                              ground_truth.camera_poses[0].rotation.ry,
                              ground_truth.camera_poses[0].rotation.rz);
    std::cout << std::format("  Translation: ({:.4f}, {:.4f}, {:.4f})\n",
                              ground_truth.camera_poses[0].tx,
                              ground_truth.camera_poses[0].ty,
                              ground_truth.camera_poses[0].tz);
    
    std::cout << "\nNoisy initial camera 0 pose:\n";
    std::cout << std::format("  Rotation: ({:.4f}, {:.4f}, {:.4f})\n",
                              estimated.camera_poses[0].rotation.rx,
                              estimated.camera_poses[0].rotation.ry,
                              estimated.camera_poses[0].rotation.rz);
    std::cout << std::format("  Translation: ({:.4f}, {:.4f}, {:.4f})\n",
                              estimated.camera_poses[0].tx,
                              estimated.camera_poses[0].ty,
                              estimated.camera_poses[0].tz);
    
    std::cout << "\nRunning Bundle Adjustment optimization...\n";
    
    OptimizationOptions options;
    options.max_iterations = 100;
    options.convergence_threshold = 1e-8;
    options.verbose = true;
    
    BundleAdjustment ba(options);
    auto result = ba.optimize(estimated, observations);
    
    std::cout << "\n=== Optimization Results ===\n";
    std::cout << std::format("Converged: {}\n", result.converged ? "Yes" : "No");
    std::cout << std::format("Iterations: {}\n", result.iterations);
    std::cout << std::format("Initial cost: {:.6f}\n", result.initial_cost);
    std::cout << std::format("Final cost: {:.6f}\n", result.final_cost);
    std::cout << std::format("Duration: {} ms\n", result.duration.count());
    std::cout << std::format("Termination reason: {}\n", result.termination_reason);
    
    std::cout << "\nOptimized camera 0 pose:\n";
    std::cout << std::format("  Rotation: ({:.4f}, {:.4f}, {:.4f})\n",
                              estimated.camera_poses[0].rotation.rx,
                              estimated.camera_poses[0].rotation.ry,
                              estimated.camera_poses[0].rotation.rz);
    std::cout << std::format("  Translation: ({:.4f}, {:.4f}, {:.4f})\n",
                              estimated.camera_poses[0].tx,
                              estimated.camera_poses[0].ty,
                              estimated.camera_poses[0].tz);
    
    double rot_error = 0.0;
    double trans_error = 0.0;
    for (size_t i = 0; i < num_cameras; ++i) {
        rot_error += std::abs(estimated.camera_poses[i].rotation.rx - ground_truth.camera_poses[i].rotation.rx);
        rot_error += std::abs(estimated.camera_poses[i].rotation.ry - ground_truth.camera_poses[i].rotation.ry);
        rot_error += std::abs(estimated.camera_poses[i].rotation.rz - ground_truth.camera_poses[i].rotation.rz);
        trans_error += std::abs(estimated.camera_poses[i].tx - ground_truth.camera_poses[i].tx);
        trans_error += std::abs(estimated.camera_poses[i].ty - ground_truth.camera_poses[i].ty);
        trans_error += std::abs(estimated.camera_poses[i].tz - ground_truth.camera_poses[i].tz);
    }
    rot_error /= (num_cameras * 3);
    trans_error /= (num_cameras * 3);
    
    std::cout << std::format("\nAverage rotation error: {:.6f} rad\n", rot_error);
    std::cout << std::format("Average translation error: {:.6f}\n", trans_error);
    
    return 0;
}

int runTests();

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }
    
    std::string arg = argv[1];
    
    if (arg == "--demo") {
        return runDemo();
    } else if (arg == "--test") {
        return runTests();
    } else if (arg == "--help") {
        printUsage(argv[0]);
        return 0;
    } else {
        std::cerr << std::format("Unknown option: {}\n", arg);
        printUsage(argv[0]);
        return 1;
    }
}

int runTests() {
    std::cout << "=== Running Unit Tests ===\n\n";
    
    int passed = 0;
    int failed = 0;
    
    auto test = [&](const char* name, auto&& func) {
        std::cout << std::format("Test: {} ... ", name);
        try {
            if (func()) {
                std::cout << "PASSED\n";
                ++passed;
            } else {
                std::cout << "FAILED\n";
                ++failed;
            }
        } catch (const std::exception& e) {
            std::cout << std::format("FAILED (exception: {})\n", e.what());
            ++failed;
        }
    };
    
    test("Matrix construction", []() {
        Matrix<double> m(3, 3);
        return m.rows() == 3 && m.cols() == 3;
    });
    
    test("Matrix identity", []() {
        Matrix<double> m(3, 3);
        m.setIdentity();
        return std::abs(m(0, 0) - 1.0) < 1e-10 && std::abs(m(1, 1) - 1.0) < 1e-10 &&
               std::abs(m(2, 2) - 1.0) < 1e-10 && std::abs(m(0, 1)) < 1e-10;
    });
    
    test("Matrix multiplication", []() {
        Matrix<double> a(2, 3, 1.0);
        Matrix<double> b(3, 2, 2.0);
        auto c = a * b;
        return c.rows() == 2 && c.cols() == 2 && std::abs(c(0, 0) - 6.0) < 1e-10;
    });
    
    test("Matrix transpose", []() {
        Matrix<double> m(2, 3);
        m(0, 1) = 5.0;
        auto mt = m.transpose();
        return mt.rows() == 3 && mt.cols() == 2 && std::abs(mt(1, 0) - 5.0) < 1e-10;
    });
    
    test("Matrix addition", []() {
        Matrix<double> a(2, 2, 1.0);
        Matrix<double> b(2, 2, 2.0);
        auto c = a + b;
        return std::abs(c(0, 0) - 3.0) < 1e-10;
    });
    
    test("Matrix norm", []() {
        Matrix<double> m(2, 1);
        m(0, 0) = 3.0;
        m(1, 0) = 4.0;
        return std::abs(m.norm() - 5.0) < 1e-10;
    });
    
    test("SO3 rotation matrix properties", []() {
        // Test that rotation matrix is orthogonal: R^T * R = I
        SO3 rot(0.1, 0.2, 0.3);
        auto R = rot.toRotationMatrix();
        auto R_T = R.transpose();
        auto I = R_T * R;
        // Check diagonal is ~1 and off-diagonal is ~0
        for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j) {
                double expected = (i == j) ? 1.0 : 0.0;
                if (std::abs(I(i, j) - expected) > 1e-6) {
                    return false;
                }
            }
        }
        return true;
    });
    
    test("SE3 transform point", []() {
        SE3 pose(SO3(0, 0, 0), 1.0, 2.0, 3.0);
        Matrix<double> point(3, 1);
        point(0, 0) = 1.0;
        point(1, 0) = 0.0;
        point(2, 0) = 0.0;
        auto transformed = pose.transformPoint(point);
        return std::abs(transformed(0, 0) - 2.0) < 1e-10 &&
               std::abs(transformed(1, 0) - 2.0) < 1e-10 &&
               std::abs(transformed(2, 0) - 3.0) < 1e-10;
    });
    
    test("SE3 project point", []() {
        SE3 pose(SO3(0, 0, 0), 0.0, 0.0, 0.0);
        Matrix<double> point(3, 1);
        point(0, 0) = 1.0;
        point(1, 0) = 1.0;
        point(2, 0) = 10.0;
        auto uv = pose.projectPoint(point, 500.0, 500.0, 320.0, 240.0);
        return std::abs(uv(0, 0) - 370.0) < 1e-6 && std::abs(uv(1, 0) - 290.0) < 1e-6;
    });
    
    test("LDLT solver", []() {
        Matrix<double> A(3, 3);
        A(0, 0) = 4; A(0, 1) = 2; A(0, 2) = 1;
        A(1, 0) = 2; A(1, 1) = 5; A(1, 2) = 3;
        A(2, 0) = 1; A(2, 1) = 3; A(2, 2) = 6;
        
        Matrix<double> b(3, 1);
        b(0, 0) = 7;
        b(1, 0) = 10;
        b(2, 0) = 10;
        
        auto x = solveLinearSystemLDLT(A, b);
        
        auto residual = A * x - b;
        return residual.norm() < 1e-6;
    });
    
    test("Bundle Adjustment convergence", []() {
        Camera camera(800.0, 800.0, 320.0, 240.0);
        BAState state;
        state.camera_intrinsics = camera;
        
        state.camera_poses.emplace_back(SO3(0, 0, 0), 0, 0, 5);
        state.camera_poses.emplace_back(SO3(0.1, 0, 0), 1, 0, 5);
        
        Matrix<double> pt1(3, 1);
        pt1(0, 0) = 0; pt1(1, 0) = 0; pt1(2, 0) = 10;
        state.points_3d.push_back(pt1);
        
        Matrix<double> pt2(3, 1);
        pt2(0, 0) = 1; pt2(1, 0) = 1; pt2(2, 0) = 10;
        state.points_3d.push_back(pt2);
        
        std::vector<Observation> obs;
        obs.emplace_back(0, 0, 320.0, 240.0);
        obs.emplace_back(0, 1, 400.0, 320.0);
        obs.emplace_back(1, 0, 280.0, 240.0);
        obs.emplace_back(1, 1, 360.0, 320.0);
        
        state.camera_poses[0].tx = 0.1;
        state.camera_poses[1].rotation.rx = 0.15;
        
        OptimizationOptions opts;
        opts.max_iterations = 50;
        opts.verbose = false;
        
        BundleAdjustment ba(opts);
        auto result = ba.optimize(state, obs);
        
        return result.converged && result.final_cost < result.initial_cost;
    });
    
    std::cout << std::format("\n=== Test Summary ===\n");
    std::cout << std::format("Passed: {}\n", passed);
    std::cout << std::format("Failed: {}\n", failed);
    std::cout << std::format("Total: {}\n", passed + failed);
    
    return failed == 0 ? 0 : 1;
}
