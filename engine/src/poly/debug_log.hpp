// strata-poly's debug mode: STRATA_DEBUG=1 in the environment, or --debug (which sets it, and TINYNV_DEBUG=1 for the
// macuda shim, before anything prints).  On, the engine's running notes are printed too: the attention caches growing
// and giving VRAM back, the expert cache moving between the card and the CPU, the staging buffer, the recordings.
// Off (the default), the log keeps what went wrong (errors, warnings, refusals), the load summary, and every line the
// server reads (the per-request "strata serve: prompt" line, the load progress, the conversation cache).
#pragma once

#include <cstdio>
#include <cstdlib>

namespace strata::poly {

inline bool debug_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DEBUG");
        return e != nullptr && *e != '\0' && *e != '0';
    }();
    return on;
}

}  // namespace strata::poly

#define STRATA_DEBUG_LOG(...)                                                \
    do {                                                                     \
        if (::strata::poly::debug_on()) std::fprintf(stderr, __VA_ARGS__);  \
    } while (0)
