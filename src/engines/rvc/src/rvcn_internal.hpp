// rvc-native: shared between the translation units of the C API (not installed).
#pragma once
// thread-local message returned by rvcn_last_error()
void rvcn_internal_set_err(const char* m);
