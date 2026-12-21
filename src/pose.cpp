#include "pose.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace task2 {
using namespace cv;
std::optional<Pose> solve(const task1::Result &box) {
  const auto &p = box.corners;
  if (p.size() != 4 || !isContourConvex(p) || contourArea(p) < 16)
    return std::nullopt;

  // 在对角线 AC 上找到交点 A + k * AC，透视下它未必是 AC 中点。
  Point2d a = p[0], b = p[1], ac = p[2] - p[0], bd = p[3] - p[1];
  double denom = ac.cross(bd);
  if (std::abs(denom) < 1e-8)
    return std::nullopt;
  double k = (b - a).cross(bd) / denom;
  Pose pose;
  pose.center = a + k * ac;
  pose.color = box.label;

  // 左上、右上、右下、左下，与 detector.hpp 的顺序一一对应。
  constexpr double w = 0.135 / 2, h = 0.056 / 2;
  static const std::vector<Point3d> model = {
      {-w, -h, 0}, {w, -h, 0}, {w, h, 0}, {-w, h, 0}};
  const Matx33d camera(1739, 0, 320, 0, 1739, 320, 0, 0, 1);
  std::vector<Point2d> pixels(p.begin(), p.end());
  if (!solvePnP(model, pixels, camera, noArray(), pose.r, pose.t, false,
                SOLVEPNP_IPPE) ||
      !(pose.t[2] > 0) || !checkRange(Mat(pose.r)) || !checkRange(Mat(pose.t)))
    return std::nullopt;
  return pose;
}
} // namespace task2
