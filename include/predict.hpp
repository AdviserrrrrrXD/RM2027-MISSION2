#pragma once
#include "pose.hpp"
#include <deque>

namespace task2 {
struct Track {
  int id;
  Pose pose;
  cv::Point2d velocity{}; // 像素/秒
  std::deque<std::pair<double, cv::Point2d>> history;
  cv::Point2d after(double seconds) const {
    return pose.center + velocity * seconds;
  }
};
class Predictor {
  int nextId = 1;
  std::vector<Track> tracks;

public:
  std::vector<Track> update(const std::vector<Pose> &poses, double now);
};
} // namespace task2
