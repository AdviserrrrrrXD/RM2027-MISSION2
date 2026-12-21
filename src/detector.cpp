#include "detector.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
using namespace cv;
using namespace std;
namespace task1 {
namespace {
struct Bar {
  Point2f top, bottom, center;
  float length, color;
};
// 将亮色数字归一化后和示意图中的 3 比较，允许轻微倾斜。
double similarity(const Mat &mask, Rect box, const Mat &ref) {
  Mat small;
  resize(mask(box), small, ref.size(), 0, 0, INTER_AREA);
  double best = 0;
  for (double k : {-0.22, -0.11, 0., 0.11, 0.22}) {
    Mat aligned, score;
    warpAffine(small, aligned, Matx23d(1, k, -28 * k, 0, 1, 0), ref.size());
    matchTemplate(aligned, ref, score, TM_CCOEFF_NORMED);
    best = max(best, double(score.at<float>(0, 0)));
  }
  return best;
}

// 在数字中段重新分割灯条，隔开与底部装饰相连的亮区。
// 候选仍需通过数字、颜色和几何检查，不复用上一帧的位置。
vector<Result> detectAtLevel(const Mat &frame, const Mat &ref, int level,
                             bool retry = false) {
  Mat green, mask;
  extractChannel(frame, green, 1);
  threshold(green, mask, level, 255, THRESH_BINARY);
  vector<vector<Point>> contours;
  findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
  vector<Rect> digits;
  vector<Bar> bars;
  if (retry) {
    Mat band = Mat::zeros(mask.size(), CV_8U);
    for (const auto &contour : contours) {
      Rect b = boundingRect(contour);
      if (b.height < 25 || b.width < .2 * b.height ||
          b.width > .93 * b.height || similarity(mask, b, ref) < .46)
        continue;
      digits.push_back(b);
      int margin = cvRound(.21 * b.height);
      Rect strip(b.x - b.width, b.y + margin, 3 * b.width,
                 b.height - 2 * margin);
      strip &= Rect({}, mask.size());
      mask(strip).copyTo(band(strip));
    }
    if (digits.empty())
      return {};
    morphologyEx(band, band, MORPH_OPEN,
                 getStructuringElement(MORPH_RECT, {3, 5}));
    findContours(band, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
  }

  for (auto &contour : contours) {
    Rect b = boundingRect(contour);
    if (b.height < 14 || b.width < 3)
      continue;
    double aspect = double(b.width) / b.height;
    if (!retry && aspect > .20 && aspect < .93 && b.height >= 25)
      digits.push_back(b);
    if (aspect > .72 || contourArea(contour) < b.area() * .24)
      continue;
    // 灯芯往往过曝变白，取灯芯周围的红蓝差判断颜色。
    int pad = max(3, b.height / 9);
    Rect roi = (b + Size(2 * pad, 0) - Point(pad, 0)) & Rect({}, frame.size());
    Scalar avg = mean(frame(roi));
    double diff = avg[2] - avg[0];
    if (abs(diff) < 12)
      continue;
    RotatedRect r = minAreaRect(contour);
    Point2f pts[4];
    r.points(pts);
    sort(pts, pts + 4, [](Point2f a, Point2f b) { return a.y < b.y; });
    auto top = (pts[0] + pts[1]) * .5f, bottom = (pts[2] + pts[3]) * .5f;
    float len = norm(bottom - top);
    if (len < 14 || abs(top.x - bottom.x) > .49 * len)
      continue;
    bars.push_back({top, bottom, r.center, len, float(diff)});
  }
  vector<Result> candidates;
  for (auto &l : bars)
    for (auto &r : bars) {
      float h = (l.length + r.length) * .5f, w = r.center.x - l.center.x;
      if (w < .85 * h || w > 2.95 * h || l.color * r.color <= 0)
        continue;
      if (abs(l.length - r.length) > .48 * h ||
          abs(l.center.y - r.center.y) > .48 * h)
        continue;
      auto mid = (l.center + r.center) * .5f;
      for (Rect b : digits) {
        if (b.height < 1.32 * h || b.height > 2.35 * h || b.width < .25 * w ||
            b.width > .8 * w)
          continue;
        auto delta = Point2f(b.x + b.width * .5f, b.y + b.height * .5f) - mid;
        if (abs(delta.x) > .2 * w || abs(delta.y) > .35 * h)
          continue;
        double match = similarity(mask, b, ref);
        if (match < .42)
          continue;
        double rank = match + .16 * w / h + .001 * h - .15 * norm(delta) / h;
        candidates.push_back({{l.top, r.top, r.bottom, l.bottom},
                              l.color > 0 ? "red" : "blue",
                              rank});
      }
    }
  return candidates;
}

} // namespace

vector<Result> detect(const Mat &frame, const Mat &ref) {
  vector<Result> results;
  // 每轮先选高分候选。已接收的框优先，避免不同阈值重复标注。
  auto mergeCandidates = [&](vector<Result> candidates) {
    stable_sort(
        candidates.begin(), candidates.end(),
        [](const Result &a, const Result &b) { return a.score > b.score; });
    for (auto &candidate : candidates) {
      const Rect box = boundingRect(candidate.corners);
      bool duplicate =
          any_of(results.begin(), results.end(), [&](const Result &existing) {
            const Rect other = boundingRect(existing.corners);
            return (box & other).area() > .35 * min(box.area(), other.area());
          });
      if (!duplicate)
        results.push_back(std::move(candidate));
    }
  };
  // 一帧内不同区域曝光不同，找到第一块后仍检查其余区域。
  for (int level : {205, 160, 238})
    mergeCandidates(detectAtLevel(frame, ref, level));
  for (int level : {205, 155})
    mergeCandidates(detectAtLevel(frame, ref, level, true));
  return results;
}
} // namespace task1
