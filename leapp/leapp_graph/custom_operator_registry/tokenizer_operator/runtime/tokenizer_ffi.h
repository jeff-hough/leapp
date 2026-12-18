// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
extern "C" {
struct TokenBatch { int64_t rows, width; const int64_t* data; };
const char* leapp_text_error();
TokenBatch* leapp_tokenize_config(const uint8_t*, size_t, const uint8_t*,
                                  const int64_t*, size_t, size_t, bool);
void leapp_token_batch_destroy(TokenBatch*);
}
