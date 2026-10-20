# Keep the executable and runtime libraries in build/ for the dual launcher.
set(native_strip_command)
if("${BUILD_TYPE}" STREQUAL "Release")
    set(native_strip_command COMMAND ${CMAKE_STRIP} $<TARGET_FILE:${PROJECT_ID}>)
endif()

set(native_library_command)
if(g_dynamic_libs)
    set(native_library_command COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${g_dynamic_libs} "${CMAKE_BINARY_DIR}/dl_lib/")
endif()

add_custom_command(TARGET ${PROJECT_ID} POST_BUILD
    ${native_strip_command}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/dl_lib"
    ${native_library_command}
    COMMENT "Prepare native executable and runtime libraries"
    VERBATIM)
