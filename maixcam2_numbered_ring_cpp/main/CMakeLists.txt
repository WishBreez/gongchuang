append_srcs_dir(ADD_SRCS "src")
list(APPEND ADD_REQUIREMENTS basic nn vision opencv pthread peripheral)
register_component()

set_source_files_properties(src/stacking_locator.cpp PROPERTIES COMPILE_OPTIONS "-O3")
