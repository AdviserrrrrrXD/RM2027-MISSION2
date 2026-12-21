#pragma once
#include "detector.hpp"
#include <optional>

namespace task2 {
struct Pose {
  cv::Point2d center; // 对角线交点，单位为像素
  cv::Vec3d t, r;     // 平移（米）和旋转向量（弧度）
  std::string color;
};
std::optional<Pose> solve(const task1::Result &box);
} // namespace task2
