#include "cli_identity.h"
#include "dw_version.h"

// Catch a silently downgraded host compiler even outside the CMake build.
#if defined(_MSVC_LANG)
static_assert(_MSVC_LANG >= 202002L, "DeconLynx requires C++20");
#else
static_assert(__cplusplus >= 202002L, "DeconLynx requires C++20");
#endif

extern "C" const char *deconlynx_cli_identity(void)
{
    // The generated version identifies upstream, not a DeconLynx release.
    return "DeconLynx (based on Deconwolf " deconwolf_version ")";
}
