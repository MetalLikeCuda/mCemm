cmake_minimum_required(VERSION 3.10)
project(mCemm)

set(CMAKE_C_FLAGS_RELEASE "-O2 -Wall -Wextra")
set(CMAKE_BUILD_TYPE Release)

set(LIBRARY_SOURCES
    modules/mCemm/mCemm.m
    modules/update/update.m
)

set(EXECUTABLE_SOURCES
    main.m
)

find_package(CURL REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(JSONC REQUIRED IMPORTED_TARGET json-c)

add_library(mCemm_shared SHARED ${LIBRARY_SOURCES})

set_target_properties(mCemm_shared PROPERTIES
    OUTPUT_NAME "mCemm"
    INSTALL_NAME_DIR "@rpath"
)

target_link_libraries(mCemm_shared PRIVATE
    PkgConfig::JSONC
    CURL::libcurl
    "-framework Foundation"
    "-framework Metal"
    "-ObjC"
)

add_executable(mCemm ${EXECUTABLE_SOURCES})

target_link_libraries(mCemm PRIVATE
    mCemm_shared
    PkgConfig::JSONC
    CURL::libcurl
    "-framework Foundation"
    "-framework Metal"
    "-ObjC"
)

set_target_properties(mCemm PROPERTIES
    BUILD_RPATH "${CMAKE_BINARY_DIR}"
    INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib"
)

install(TARGETS mCemm_shared mCemm
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
)

install(DIRECTORY include/ DESTINATION include/mCemm)
