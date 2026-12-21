#include "draw.hpp"
#include "predict.hpp"
#include "video.hpp"
#include <filesystem>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

static void display(Mat &frame, const task2::Track &track, int row) {
  const auto &p = track.pose;
  auto id = "#" + to_string(track.id);
  Scalar cyan(255, 255, 0);
  circle(frame, p.center, 3, cyan, FILLED, LINE_AA);
  putText(frame, id, Point(p.center) + Point(6, -6), FONT_HERSHEY_SIMPLEX, 0.47,
          cyan, 1, LINE_AA);
  // 至少有两次观测，才知道运动方向。
  if (track.history.size() >= 2)
    circle(frame, track.after(0.1), 9, Scalar(0, 0, 255), 2, LINE_AA);

  const auto &t = p.t;
  const auto &r = p.r;
  string line = id + format("  XYZ(m) %.2f %.2f %.2f   r(rad) %.2f %.2f %.2f",
                            t[0], t[1], t[2], r[0], r[1], r[2]);
  Point pos(6, 20 + 24 * row);
  putText(frame, line, pos, FONT_HERSHEY_SIMPLEX, 0.51, Scalar::all(0), 3,
          LINE_AA);
  putText(frame, line, pos, FONT_HERSHEY_SIMPLEX, 0.51, Scalar::all(255), 1,
          LINE_AA);
}

int main(int argc, char **argv) try {
  if (argc < 2 || argc > 3) {
    cerr << "用法: task2 输入视频 [输出.avi]\n";
    return 1;
  }
  setNumThreads(2);
  auto dir = fs::canonical("/proc/self/exe").parent_path();
  Mat ref = imread((dir / "three.png").string(), IMREAD_GRAYSCALE);
  if (ref.empty())
    throw runtime_error("无法读取 three.png");

  task2::Predictor predictor; // 放在循环外，才能记住上一帧的位置。
  int solved = 0, predicted = 0, multi = 0;
  auto processFrame = [&](Mat &frame, double time) {
    vector<task2::Pose> poses;
    for (const auto &box : task1::detect(frame, ref)) {
      auto pose = task2::solve(box);
      if (pose)
        poses.push_back(*pose);
      task1::drawResult(frame, box);
    }
    auto targets = predictor.update(poses, time);
    multi += targets.size() > 1;
    int row = 0;
    for (const auto &target : targets) {
      display(frame, target, row++);
      ++solved;
      predicted += target.history.size() >= 2;
    }
  };
  int frames =
      task1::processVideo(argv[1], argc == 3 ? argv[2] : "", processFrame);
  cout << "frames=" << frames << " poses=" << solved
       << " predictions=" << predicted << " multi_frames=" << multi << endl;
  return frames ? 0 : 1;
} catch (const exception &e) {
  cerr << e.what() << endl;
  return 1;
}
