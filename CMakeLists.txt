cmake_minimum_required(VERSION 3.21)
project(keel_linalg VERSION 1.3.3 LANGUAGES CXX)

option(KEEL_LINALG_WITH_HIGHWAY "Enable Google Highway SIMD acceleration in keel_linalg" ON)
option(KEEL_LINALG_WITH_THREADS "Enable multi-threaded parallel execution via keel::ThreadPool" ON)
option(KEEL_LINALG_NO_EXCEPTIONS_RTTI "Compile keel_linalg without C++ exceptions and RTTI" OFF)
option(KEEL_LINALG_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in keel_linalg" ${PROJECT_IS_TOP_LEVEL})
option(KEEL_LINALG_BUILD_TESTS "Build keel_linalg unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})
option(KEEL_LINALG_BUILD_BENCHMARKS "Build keel_linalg benchmarks (including OpenBLAS comparison)" ${PROJECT_IS_TOP_LEVEL})

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    endif()
    if(KEEL_LINALG_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        db60e336f83ea45ff9e6c70bf604c9810551119a
    )
    FetchContent_MakeAvailable(keel)
endif()

if(KEEL_LINALG_WITH_HIGHWAY)
    if(NOT TARGET hwy)
        find_package(hwy QUIET CONFIG)
        if(TARGET hwy::hwy AND NOT TARGET hwy)
            add_library(hwy ALIAS hwy::hwy)
        endif()
    endif()
    if(NOT TARGET hwy)
        include(FetchContent)
        if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_HIGHWAY)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
            endif()
        endif()
        set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
        set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
        if(NOT POLICY CMP0218)
            set(_keel_linalg_saved_warn_deprecated "${CMAKE_WARN_DEPRECATED}")
            set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)
        endif()
        FetchContent_Declare(
            highway
            GIT_REPOSITORY https://github.com/google/highway.git
            GIT_TAG        1.2.0
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(highway)
        if(NOT POLICY CMP0218 AND DEFINED _keel_linalg_saved_warn_deprecated AND NOT "${_keel_linalg_saved_warn_deprecated}" STREQUAL "")
            set(CMAKE_WARN_DEPRECATED "${_keel_linalg_saved_warn_deprecated}" CACHE BOOL "" FORCE)
        endif()
    endif()
endif()

set(KEEL_LINALG_SOURCES
    src/blas_common.cpp
    src/lu.cpp
    src/cholesky_ldl.cpp
    src/band_tridiag.cpp
    src/solve.cpp
    src/qr_lq.cpp
    src/lstsq.cpp
    src/svd.cpp
    src/eig_sym.cpp
    src/factor_updates.cpp
    src/eig_schur.cpp
    src/qz.cpp
    src/matrix_functions.cpp
    src/batch_ops.cpp
    src/special_solvers.cpp
    src/svd_sketch.cpp
    src/gallery.cpp
    src/tensor_manip.cpp
    src/decomp_cache.cpp
)

if(KEEL_LINALG_WITH_HIGHWAY)
    list(APPEND KEEL_LINALG_SOURCES
        src/blas1_highway.cpp
        src/blas2_highway.cpp
        src/blas3_highway.cpp
        src/symm_syrk_highway.cpp
        src/transpose_highway.cpp
        src/trsm_trmm_highway.cpp
    )
else()
    list(APPEND KEEL_LINALG_SOURCES
        src/blas1_portable.cpp
        src/blas2_portable.cpp
        src/blas3_portable.cpp
        src/transpose_portable.cpp
        src/trsm_syrk_portable.cpp
    )
endif()

add_library(keel_linalg STATIC ${KEEL_LINALG_SOURCES})
add_library(keel::linalg ALIAS keel_linalg)

target_link_libraries(keel_linalg PUBLIC keel::keel)
if(KEEL_LINALG_WITH_HIGHWAY)
    target_link_libraries(keel_linalg PRIVATE hwy)
    target_compile_definitions(keel_linalg PRIVATE KEEL_LINALG_WITH_HIGHWAY=1)
    get_target_property(_keel_linalg_hwy_inc hwy INTERFACE_INCLUDE_DIRECTORIES)
    if(_keel_linalg_hwy_inc)
        target_include_directories(keel_linalg SYSTEM PRIVATE ${_keel_linalg_hwy_inc})
    endif()
endif()

if(KEEL_LINALG_WITH_THREADS)
    target_compile_definitions(keel_linalg PRIVATE KEEL_LINALG_WITH_THREADS=1)
endif()

target_compile_features(keel_linalg PUBLIC cxx_std_20)
set_target_properties(keel_linalg PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(keel_linalg
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

if(MSVC)
    target_compile_options(keel_linalg PRIVATE /bigobj)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X64")
        target_compile_options(keel_linalg PRIVATE /arch:AVX2 /fp:contract)
    endif()
    if(KEEL_LINALG_WITH_HIGHWAY AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_source_files_properties(
            src/blas1_highway.cpp
            src/blas2_highway.cpp
            src/blas3_highway.cpp
            src/symm_syrk_highway.cpp
            src/trsm_trmm_highway.cpp
            PROPERTIES COMPILE_OPTIONS "/wd4127"
        )
    endif()
    if(KEEL_LINALG_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(keel_linalg PUBLIC /EHs-c- /GR-)
        target_compile_definitions(keel_linalg PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(KEEL_LINALG_NO_EXCEPTIONS_RTTI)
        target_compile_options(keel_linalg PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

if(KEEL_LINALG_BUILD_TESTS)
    enable_testing()
endif()

keel_enforce_guidelines(keel_linalg
    SCOPE ALL
    BAN_STL ON
    BAN_RAW_INTS ALL
    BAN_RAW_FLOATS ALL
    BAN_ARITHMETIC_STATIC_CAST ALL
    ALLOW_STDEXCEPT OFF
    HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ALLOWED_ANGLE_PREFIXES "hwy/"
    STANDALONE_HEADERS ${KEEL_LINALG_BUILD_TESTS}
    TEST_NAME test_guidelines_headers
    WARNINGS ON
    WARNINGS_AS_ERRORS ${KEEL_LINALG_WARNINGS_AS_ERRORS}
)

include(CMakePackageConfigHelpers)
install(TARGETS keel_linalg EXPORT keel_linalgTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/keel DESTINATION include)
install(EXPORT keel_linalgTargets
    FILE keel_linalgTargets.cmake
    NAMESPACE keel::
    DESTINATION lib/cmake/keel_linalg
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/keel_linalgConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_linalgConfig.cmake"
    INSTALL_DESTINATION lib/cmake/keel_linalg
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/keel_linalgConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/keel_linalgConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_linalgConfigVersion.cmake"
    DESTINATION lib/cmake/keel_linalg
)

if(KEEL_LINALG_BUILD_TESTS)
    add_executable(test_linalg tests/test_linalg.cpp)
    target_link_libraries(test_linalg PRIVATE keel::linalg)
    keel_enforce_guidelines(test_linalg
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        WARNINGS ON
        WARNINGS_AS_ERRORS ${KEEL_LINALG_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_linalg COMMAND test_linalg)

    get_target_property(KEEL_CORE_INC_DIRS keel::keel INTERFACE_INCLUDE_DIRECTORIES)
    set(KEEL_CORE_INC_CLEAN "")
    foreach(IDIR IN LISTS KEEL_CORE_INC_DIRS)
        string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]+)>" "\\1" IDIR_STRIPPED "${IDIR}")
        if(NOT IDIR_STRIPPED MATCHES "\\$<INSTALL_INTERFACE:" AND EXISTS "${IDIR_STRIPPED}")
            list(APPEND KEEL_CORE_INC_CLEAN "${IDIR_STRIPPED}")
        endif()
    endforeach()
    string(REPLACE ";" "|" KEEL_DEP_INC_JOINED "${KEEL_CORE_INC_CLEAN}")
    string(REPLACE ";" "|" KEEL_STD_INC_JOINED "${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES}")

    add_test(
        NAME test_header_purity
        COMMAND ${CMAKE_COMMAND}
            "-DKEEL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DKEEL_DEP_INC_DIRS=${KEEL_DEP_INC_JOINED}"
            "-DCOMPILER_PATH=${CMAKE_CXX_COMPILER}"
            "-DCOMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
            "-DSTD_INC_DIRS=${KEEL_STD_INC_JOINED}"
            "-DCMAKE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderPurity.cmake"
    )
endif()

if(KEEL_LINALG_BUILD_BENCHMARKS)
    add_executable(bench_vs_openblas benchmarks/bench_vs_openblas.cpp)
    target_link_libraries(bench_vs_openblas PRIVATE keel::linalg)
    keel_enforce_guidelines(bench_vs_openblas
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        WARNINGS ON
        WARNINGS_AS_ERRORS ${KEEL_LINALG_WARNINGS_AS_ERRORS}
    )
endif()
