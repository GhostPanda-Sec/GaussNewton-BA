# Bundle Adjustment - Gauss-Newton Optimizer

## 中文

### 简介

本项目实现了一个高性能的**Bundle Adjustment（光束法平差）**优化器，采用**高斯-牛顿法**进行非线性优化。这是SLAM（同步定位与地图构建）和三维重建领域的核心算法。

### 算法原理

Bundle Adjustment通过最小化重投影误差来同时优化相机位姿和三维点坐标：

**目标函数：**
```
min Σ ||π(K, T_i, X_j) - x_ij||²
```

其中：
- `π` 是投影函数，将3D点投影到图像平面
- `K` 是相机内参矩阵
- `T_i` 是第i个相机的位姿（SE3群）
- `X_j` 是第j个三维点
- `x_ij` 是观测到的图像坐标

**高斯-牛顿法：**
1. 计算雅可比矩阵 J 和残差 r
2. 构建正规方程：(JᵀJ)Δ = -Jᵀr
3. 使用LDLT分解求解增量 Δ
4. 更新参数：θ ← θ + Δ
5. 迭代直至收敛

### C++23特性应用

- **std::format**: 格式化输出
- **std::expected**: 错误处理（用于线性系统求解）
- **std::ranges**: 数据处理和算法
- **std::span**: 安全的数组视图
- **Concepts**: 模板约束（Numeric概念）
- **Designated initializers**: 结构体初始化
- **[[nodiscard]]**: 强制处理返回值

### 项目结构

```
BundleAdjustment/
├── include/
│   ├── matrix.hpp          # 矩阵运算库
│   ├── so3.hpp             # SO(3)/SE(3)李群实现
│   └── bundle_adjustment.hpp  # BA优化器核心
├── src/
│   └── main.cpp            # 主程序和测试
├── LICENSE                 # MIT许可证
└── README.md              # 本文件
```

### 编译与运行

**要求：**
- GCC 13+ 或 Clang 16+
- 支持C++23标准

**编译命令：**
```bash
g++ -std=c++23 -Wall -Wextra -pedantic -O3 \
    -I include \
    src/main.cpp \
    -o bundle_adjustment
```

**运行测试：**
```bash
./bundle_adjustment --test
```

**运行演示：**
```bash
./bundle_adjustment --demo
```

### 实现细节

1. **矩阵运算**: 从零实现矩阵类，支持基本运算、转置、分块操作
2. **LDLT分解**: 用于求解对称正定线性系统
3. **SE(3)李群**: 实现相机位姿的指数映射和对数映射
4. **数值微分**: 使用中心差分计算雅可比矩阵
5. **LM阻尼**: 实现Levenberg-Marquardt阻尼策略保证收敛

### 致谢

- Bundle Adjustment概念由Bundle Adjustment原始论文提出
- 高斯-牛顿法由Carl Friedrich Gauss和Isaac Newton发展
- 基于视觉SLAM的经典理论框架

---

## English

### Introduction

This project implements a high-performance **Bundle Adjustment** optimizer using the **Gauss-Newton method** for nonlinear optimization. This is a core algorithm in SLAM (Simultaneous Localization and Mapping) and 3D reconstruction.

### Algorithm Theory

Bundle Adjustment minimizes reprojection errors to simultaneously optimize camera poses and 3D point coordinates:

**Objective Function:**
```
min Σ ||π(K, T_i, X_j) - x_ij||²
```

Where:
- `π` is the projection function mapping 3D points to image plane
- `K` is the camera intrinsic matrix
- `T_i` is the i-th camera pose (SE3 group)
- `X_j` is the j-th 3D point
- `x_ij` is the observed image coordinate

**Gauss-Newton Method:**
1. Compute Jacobian matrix J and residual r
2. Build normal equation: (JᵀJ)Δ = -Jᵀr
3. Solve increment Δ using LDLT decomposition
4. Update parameters: θ ← θ + Δ
5. Iterate until convergence

### C++23 Features

- **std::format**: Formatted output
- **std::expected**: Error handling (for linear system solving)
- **std::ranges**: Data processing and algorithms
- **std::span**: Safe array views
- **Concepts**: Template constraints (Numeric concept)
- **Designated initializers**: Struct initialization
- **[[nodiscard]]**: Enforce return value handling

### Project Structure

```
BundleAdjustment/
├── include/
│   ├── matrix.hpp          # Matrix operations library
│   ├── so3.hpp             # SO(3)/SE(3) Lie group implementation
│   └── bundle_adjustment.hpp  # BA optimizer core
├── src/
│   └── main.cpp            # Main program and tests
├── LICENSE                 # MIT License
└── README.md              # This file
```

### Compilation and Execution

**Requirements:**
- GCC 13+ or Clang 16+
- C++23 standard support

**Compile:**
```bash
g++ -std=c++23 -Wall -Wextra -pedantic -O3 \
    -I include \
    src/main.cpp \
    -o bundle_adjustment
```

**Run tests:**
```bash
./bundle_adjustment --test
```

**Run demo:**
```bash
./bundle_adjustment --demo
```

### Implementation Details

1. **Matrix Operations**: Custom matrix class with basic operations, transpose, block operations
2. **LDLT Decomposition**: For solving symmetric positive definite linear systems
3. **SE(3) Lie Group**: Camera pose exponential and logarithmic maps
4. **Numerical Differentiation**: Central differences for Jacobian computation
5. **LM Damping**: Levenberg-Marquardt damping strategy for convergence

### Acknowledgments

- Bundle Adjustment concept from the original Bundle Adjustment paper
- Gauss-Newton method developed by Carl Friedrich Gauss and Isaac Newton
- Based on classical visual SLAM theoretical framework

---

## License

MIT License - See [LICENSE](LICENSE) file for details.
