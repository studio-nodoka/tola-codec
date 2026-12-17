if(TARGET TOLA::tola)
  return()
endif()
get_filename_component(_tola_prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
add_library(TOLA::tola SHARED IMPORTED)
set_target_properties(TOLA::tola PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES "${_tola_prefix}/include")
if(WIN32)
  set_target_properties(TOLA::tola PROPERTIES
    IMPORTED_LOCATION "${_tola_prefix}/bin/tola.dll"
    IMPORTED_IMPLIB "${_tola_prefix}/lib/tola.lib")
elseif(APPLE)
  set_target_properties(TOLA::tola PROPERTIES IMPORTED_LOCATION "${_tola_prefix}/lib/libtola.dylib")
else()
  set_target_properties(TOLA::tola PROPERTIES IMPORTED_LOCATION "${_tola_prefix}/lib/libtola.so")
endif()
unset(_tola_prefix)
