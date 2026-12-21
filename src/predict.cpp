#include "predict.hpp"
#include <algorithm>
#include <tuple>

namespace task2 {
using namespace std;
using namespace cv;

static void record(Track &track, const Pose &pose, double now) {
  track.pose = pose;
  auto &history = track.history;
  history.emplace_back(now, pose.center);
  // 用最近约 0.1 秒的点拟合一条直线，斜率就是速度。
  while (history.size() > 2 && now - history.front().first > 0.101)
    history.pop_front();
  double mean = 0;
  for (auto &[time, point] : history)
    mean += time;
  mean /= history.size();
  Point2d sum{};
  double weight = 0;
  for (auto &[time, point] : history) {
    double dt = time - mean;
    sum += (point - pose.center) * dt;
    weight += dt * dt;
  }
  if (weight > 0)
    track.velocity = sum / weight;
}

vector<Track> Predictor::update(const vector<Pose> &poses, double now) {
  // 短暂漏检时保留历史，超过 0.12 秒就重新开始。
  tracks.erase(remove_if(tracks.begin(), tracks.end(),
                         [&](const Track &t) {
                           return now - t.history.back().first > 0.12;
                         }),
               tracks.end());

  // 检测结果的顺序可能改变。按距离从近到远配对，每个对象只能用一次。
  vector<tuple<double, size_t, size_t>> candidates;
  for (size_t i = 0; i < tracks.size(); ++i) {
    const auto &t = tracks[i];
    double dt = now - t.history.back().first;
    for (size_t j = 0; j < poses.size(); ++j) {
      if (poses[j].color != t.pose.color)
        continue;
      double distance = norm(t.after(dt) - poses[j].center);
      if (distance < 30 + 900 * dt)
        candidates.emplace_back(distance, i, j);
    }
  }
  sort(candidates.begin(), candidates.end());
  vector<bool> used(tracks.size()), matched(poses.size());
  vector<Track> visible;
  for (auto [distance, i, j] : candidates) {
    if (used[i] || matched[j])
      continue;
    used[i] = matched[j] = true;
    record(tracks[i], poses[j], now);
    visible.push_back(tracks[i]);
  }
  for (size_t j = 0; j < poses.size(); ++j) {
    if (!matched[j]) {
      Track t{nextId++, poses[j], {}, {}};
      record(t, poses[j], now);
      tracks.push_back(t);
      visible.push_back(t);
    }
  }
  return visible;
}
} // namespace task2
