cmake_minimum_required(VERSION 3.5...3.20)
project(qdgrasp2 VERSION 1.0 LANGUAGES CXX)


# find dependencies
find_package(ament_cmake REQUIRED)

# Install Python modules
ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR qdgrasp2/src/qdgrasp2)

install(
  DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

# Install Python executables
install(PROGRAMS
    # PROGRAMS
    qdgrasp2/src/qdgrasp2/end_effectors.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
