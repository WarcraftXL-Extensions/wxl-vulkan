# mpq: the 3.3.5a client's MPQ archives, read only, in the client's order (wxl/vulkan/mpq/ClientArchives.hpp), through
# StormLib (deps/StormLib). For the offline tools and the tests only: the plugin reads the game's files through the host's
# files service (WXL_HostFilesApi) and never links it.
wxl_vulkan_add_library(wxl-vulkan-mpq
    SOURCES
        src/ArchiveOrder.cpp
        src/ClientArchives.cpp)
target_link_libraries(wxl-vulkan-mpq PRIVATE wxl-vulkan-dep-stormlib)
# Archive paths are wide strings (StormLib's TCHAR).
target_compile_definitions(wxl-vulkan-mpq PRIVATE UNICODE _UNICODE)
