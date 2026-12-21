cmake_minimum_required(VERSION 3.16)
project(Task2 LANGUAGES CXX)
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio imgcodecs calib3d)
add_library(common STATIC
    src/detector.cpp
    src/draw.cpp
    src/video.cpp
)
target_compile_features(common PUBLIC cxx_std_17)
target_include_directories(common PUBLIC include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(common PUBLIC ${OpenCV_LIBS})
configure_file(three.png three.png COPYONLY)


add_executable(task2 src/task2.cpp src/pose.cpp src/predict.cpp)
target_link_libraries(task2 PRIVATE common)

include(CTest)
if(BUILD_TESTING)
    add_executable(check_task2 tests/check.cpp src/pose.cpp src/predict.cpp)
    target_link_libraries(check_task2 PRIVATE common)
    add_test(NAME pose_and_prediction COMMAND check_task2)
endif()
