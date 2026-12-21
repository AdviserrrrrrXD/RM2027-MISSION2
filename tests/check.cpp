#include "predict.hpp"
#include <iostream>
#include <stdexcept>
using namespace task2;
void check(bool ok) {
  if (!ok)
    throw std::runtime_error("测试失败");
}
int main() {
  // 1739 像素焦距，距离 1.739 米，正视时 1 毫米正好投影为 1 像素。
  task1::Result box{{{253, 292}, {388, 292}, {388, 348}, {253, 348}}, "blue"};
  auto p = solve(box);
  check(p && std::abs(p->t[2] - 1.739) < 0.001 &&
        cv::norm(p->center - cv::Point2d(320.5, 320)) < 0.001);
  check(!solve({}));
  Predictor tracker;
  Pose a = *p, b = *p;
  a.center = {100, 200};
  b.center = {500, 200};
  auto first = tracker.update({a, b}, 0);
  for (int i = 1; i <= 3; ++i) {
    a.center.x += 5;
    b.center.x -= 3;
    auto visible = tracker.update({b, a}, i / 30.0);
    check(visible.size() == 2);
    for (auto &t : visible) {
      double expected =
          t.id == first[0].id ? 100 + 5 * (i + 3) : 500 - 3 * (i + 3);
      check(std::abs(t.after(0.1).x - expected) < 0.001);
    }
  }
  check(tracker.update({}, 0.2).empty());
  check(tracker.update({a}, 0.4).front().history.size() == 1);
  std::cout << "OK\n";
}
