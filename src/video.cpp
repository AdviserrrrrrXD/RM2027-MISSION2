#include "video.hpp"
#include <algorithm>
#include <filesystem>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <stdexcept>
using namespace cv;
using namespace std;
namespace fs = std::filesystem;

namespace task1 {
int processVideo(const string &input, const string &output,
                 const function<void(Mat &, double)> &process) {
  VideoCapture cap(input);
  if (!cap.isOpened())
    throw runtime_error("无法打开视频 " + input);
  double fps = cap.get(CAP_PROP_FPS);
  if (!(fps > 0))
    fps = 30;
  VideoWriter out;

  if (!output.empty()) {
    if (fs::exists(output))
      throw runtime_error("输出已存在，请换文件名");
    if (!out.open(output, VideoWriter::fourcc('M', 'J', 'P', 'G'), fps,
                  {640, 640}))
      throw runtime_error("无法创建输出视频 " + output);
  }
  int frames = 0;
  Mat frame;
  while (cap.read(frame)) {
    if (frame.size() != Size(640, 640))
      throw runtime_error("需要 640x640 视频");
    ++frames;
    process(frame, (frames - 1) / fps);
    if (out.isOpened())
      out.write(frame);
    else {
      imshow("Video", frame);
      int key = waitKey(max(1, cvRound(1000 / fps)));
      if (key == ' ')
        key = waitKey(0);
      if (key == 27 || key == 'q' ||
          getWindowProperty("Video", WND_PROP_VISIBLE) < 1)
        break;
    }
  }

  return frames;
}
} // namespace task1
