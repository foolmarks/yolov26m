cmake_minimum_required(VERSION 3.16)
project(usb_insight LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(SimaNeat REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(Threads REQUIRED)

add_executable(usb_insight src/main.cpp)
target_link_libraries(usb_insight PRIVATE SimaNeat::sima_neat ${OpenCV_LIBS} Threads::Threads)
