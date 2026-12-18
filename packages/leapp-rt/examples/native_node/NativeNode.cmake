# SPDX-License-Identifier: Apache-2.0
# Linux CPU proof of concept. Each install prefix stages one node.
function(leapp_register_plugin)
  cmake_parse_arguments(PARSE_ARGV 0 node "" "TARGET" "FILES")
  if(NOT TARGET "${node_TARGET}" OR node_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "Expected TARGET and optional FILES")
  endif()
  set_target_properties("${node_TARGET}" PROPERTIES INSTALL_RPATH "$ORIGIN")
  install(TARGETS "${node_TARGET}" LIBRARY DESTINATION lib)
  # Inspect the linked file, including transitive dependencies. System and host
  # SDK libraries are supplied by the deployment environment.
  install(CODE "
    file(GET_RUNTIME_DEPENDENCIES LIBRARIES \"$<TARGET_FILE:${node_TARGET}>\"
      RESOLVED_DEPENDENCIES_VAR deps
      POST_EXCLUDE_REGEXES \"^/lib/\" \"^/lib64/\" \"^/usr/lib/\")
    foreach(dep IN LISTS deps)
      file(INSTALL DESTINATION \"\${CMAKE_INSTALL_PREFIX}/lib\" TYPE FILE
        FOLLOW_SYMLINK_CHAIN FILES \"\${dep}\")
    endforeach()")
  install(FILES ${node_FILES} DESTINATION config)
endfunction()
