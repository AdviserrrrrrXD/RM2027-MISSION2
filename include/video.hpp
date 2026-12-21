#pragma once
#include <functional>
#include <opencv2/core.hpp>
#include <string>

namespace task1 {
// 每帧传入画面和录像时间（秒）。输出路径为空时预览，返回已处理帧数。
int processVideo(const std::string &input, const std::string &output,
                 const std::function<void(cv::Mat &, double)> &process);
} // namespace task1
