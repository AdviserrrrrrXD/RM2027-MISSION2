#include "draw.hpp"
#include <algorithm>
#include <opencv2/imgproc.hpp>
using namespace cv;
namespace task1 {
void drawResult(Mat &frame, const Result &result) {
  if (result.corners.empty())
    return;
  polylines(frame, result.corners, true, Scalar(0, 255, 0), 2, LINE_AA);
  Point pos = result.corners[0];
  pos.x = std::clamp(pos.x, 2, 560);
  pos.y = std::clamp(pos.y - 12, 26, 635);
  putText(frame, result.label, pos, FONT_HERSHEY_SIMPLEX, .85, Scalar(), 5,
          LINE_AA);
  putText(frame, result.label, pos, FONT_HERSHEY_SIMPLEX, .85,
          Scalar(0, 255, 0), 2, LINE_AA);
}
} // namespace task1
