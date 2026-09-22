# Creating a package

A ROS 2 package is the unit you build and install. Use the ros2 pkg create
command to lay one out with the right files already in place.

## Build types

For a CMake package, pass --build-type ament_cmake to ros2 pkg create. For a
pure Python package, pass --build-type ament_python instead. Mixing the two in
one package is not supported; use ament_cmake_python when you need both.

## Building

Run colcon build from the root of the workspace. To build a single package
instead of everything, pass --packages-select followed by the package name.
Source the install/setup.bash file afterwards so the new package is on the
environment path.
