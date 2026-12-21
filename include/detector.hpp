#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace task1 {
struct Result {
  // 四角依次为左上、右上、右下、左下。
  std::vector<cv::Point> corners;
  std::string label;
  double score = 0;
};

// 输入 BGR 帧和灰度数字模板，不修改原图。
std::vector<Result> detect(const cv::Mat &frame, const cv::Mat &ref);
} // namespace task1
