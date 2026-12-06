cmake_minimum_required(VERSION 3.16)
project(bookfeat CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(bookfeat_core src/bookfeat.cpp)
target_compile_options(bookfeat_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(bookfeat src/main.cpp)
target_link_libraries(bookfeat PRIVATE bookfeat_core)

enable_testing()
add_executable(test_bookfeat tests/test_bookfeat.cpp)
target_link_libraries(test_bookfeat PRIVATE bookfeat_core)
add_test(NAME bookfeat_unit COMMAND test_bookfeat)
