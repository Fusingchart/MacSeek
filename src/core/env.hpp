#pragma once
#include <cstdlib>
#include <string>
namespace ms {
inline long env_int(const char* name, long dflt) { const char* v = getenv(name); return v && *v ? strtol(v, nullptr, 10) : dflt; }
inline bool env_bool(const char* name, bool dflt) { return env_int(name, dflt ? 1 : 0) != 0; }
inline double env_f(const char* name, double dflt) { const char* v = getenv(name); return v && *v ? strtod(v, nullptr) : dflt; }
inline std::string env_str(const char* name, const char* dflt) { const char* v = getenv(name); return v ? v : dflt; }
}
