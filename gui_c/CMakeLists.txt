cmake_minimum_required(VERSION 3.16)
project(LoopForge1B_GUI C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(CORE_SOURCES
    src/core.c
    src/json_mini.c
)

# Portable C core unit test executable
add_executable(test_core
    tests/test_core.c
    ${CORE_SOURCES}
)
target_include_directories(test_core PRIVATE src)
if(UNIX)
    target_link_libraries(test_core PRIVATE m)
endif()

# Native Zero-Port Desktop GUI executable
if(WIN32)
    add_executable(LoopForge1B WIN32
        src/win32_ui.c
        src/ipc_win32.c
        ${CORE_SOURCES}
    )
    target_include_directories(LoopForge1B PRIVATE src)
    target_link_libraries(LoopForge1B PRIVATE user32 gdi32 comctl32 dwmapi)
    if(MSVC)
        target_compile_options(LoopForge1B PRIVATE /W3 /O2 /MT)
        target_compile_options(test_core PRIVATE /W3 /O2 /MT)
    else()
        target_compile_options(LoopForge1B PRIVATE -Wall -Wextra -O2)
        target_compile_options(test_core PRIVATE -Wall -Wextra -O2)
        target_link_libraries(LoopForge1B PRIVATE m)
    endif()
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(GTK3 REQUIRED gtk+-3.0)
    add_executable(loopforge-gui
        src/linux_ui.c
        src/ipc_posix.c
        ${CORE_SOURCES}
    )
    target_include_directories(loopforge-gui PRIVATE src ${GTK3_INCLUDE_DIRS})
    target_link_libraries(loopforge-gui PRIVATE ${GTK3_LIBRARIES} pthread m)
    target_compile_options(loopforge-gui PRIVATE ${GTK3_CFLAGS_OTHER} -Wall -Wextra -O2)
endif()
