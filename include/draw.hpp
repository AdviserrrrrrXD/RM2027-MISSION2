#pragma once
#include "detector.hpp"

namespace task1 {
// 在原图上绘制，未检出时保持原图不变。
void drawResult(cv::Mat &frame, const Result &result);
} // namespace task1
