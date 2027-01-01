#pragma once

// C ABI: the caller borrows a static, null-terminated string. No ownership
// transfer, C++ types or exceptions cross the CLI boundary.
#ifdef __cplusplus
extern "C" {
#endif
const char *deconlynx_cli_identity(void);
#ifdef __cplusplus
}
#endif
