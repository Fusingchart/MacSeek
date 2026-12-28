// Unit tests for src/core/env.hpp environment parsing helpers (non-GPU).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "core/env.hpp"

using namespace ms;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                              \
    }                                                                            \
  } while (0)

namespace {

constexpr const char* kVar = "MACSEEK_TEST_ENV_VAR";

struct ScopedEnvGuard {
  const char* name;
  bool had_old = false;
  std::string old_val;
  explicit ScopedEnvGuard(const char* n) : name(n) {
    if (const char* v = getenv(name)) {
      had_old = true;
      old_val = v;
    }
    unsetenv(name);
  }
  ~ScopedEnvGuard() {
    if (had_old) setenv(name, old_val.c_str(), 1);
    else unsetenv(name);
  }
};

void test_env_int() {
  ScopedEnvGuard g(kVar);

  // Unset -> returns default
  CHECK(env_int(kVar, 0) == 0);
  CHECK(env_int(kVar, 42) == 42);
  CHECK(env_int(kVar, -7) == -7);

  // Empty string -> returns default
  setenv(kVar, "", 1);
  CHECK(env_int(kVar, 0) == 0);
  CHECK(env_int(kVar, 42) == 42);
  CHECK(env_int(kVar, -7) == -7);

  // Zero, positive, negative
  setenv(kVar, "0", 1);
  CHECK(env_int(kVar, 42) == 0);

  setenv(kVar, "1", 1);
  CHECK(env_int(kVar, 0) == 1);

  setenv(kVar, "123456", 1);
  CHECK(env_int(kVar, 0) == 123456);

  setenv(kVar, "-1", 1);
  CHECK(env_int(kVar, 5) == -1);

  setenv(kVar, "-42", 1);
  CHECK(env_int(kVar, 5) == -42);
}

void test_env_f() {
  ScopedEnvGuard g(kVar);

  // Unset -> returns default
  CHECK(std::fabs(env_f(kVar, 0.0) - 0.0) < 1e-12);
  CHECK(std::fabs(env_f(kVar, 3.25) - 3.25) < 1e-12);
  CHECK(std::fabs(env_f(kVar, -1.5) - (-1.5)) < 1e-12);

  // Empty string -> returns default
  setenv(kVar, "", 1);
  CHECK(std::fabs(env_f(kVar, 3.25) - 3.25) < 1e-12);
  CHECK(std::fabs(env_f(kVar, -1.5) - (-1.5)) < 1e-12);

  // Zero, positive, negative
  setenv(kVar, "0", 1);
  CHECK(std::fabs(env_f(kVar, 9.5) - 0.0) < 1e-12);

  setenv(kVar, "1", 1);
  CHECK(std::fabs(env_f(kVar, 0.0) - 1.0) < 1e-12);

  setenv(kVar, "45.5", 1);
  CHECK(std::fabs(env_f(kVar, 0.0) - 45.5) < 1e-12);

  setenv(kVar, "-0.75", 1);
  CHECK(std::fabs(env_f(kVar, 1.0) - (-0.75)) < 1e-12);
}

void test_env_str() {
  ScopedEnvGuard g(kVar);

  // Unset -> returns default
  CHECK(env_str(kVar, "fallback") == "fallback");
  CHECK(env_str(kVar, "") == "");

  // Empty string -> returns "" (present env var overrides default)
  setenv(kVar, "", 1);
  CHECK(env_str(kVar, "fallback") == "");

  // Explicit values
  setenv(kVar, "0", 1);
  CHECK(env_str(kVar, "fallback") == "0");

  setenv(kVar, "1", 1);
  CHECK(env_str(kVar, "fallback") == "1");

  setenv(kVar, "-1", 1);
  CHECK(env_str(kVar, "fallback") == "-1");

  setenv(kVar, "/path/to/model.gguf", 1);
  CHECK(env_str(kVar, "fallback") == "/path/to/model.gguf");
}

void test_env_bool() {
  ScopedEnvGuard g(kVar);

  // Unset -> returns default
  CHECK(env_bool(kVar, false) == false);
  CHECK(env_bool(kVar, true) == true);

  // Empty string -> returns default
  setenv(kVar, "", 1);
  CHECK(env_bool(kVar, false) == false);
  CHECK(env_bool(kVar, true) == true);

  // "0" -> false regardless of default
  setenv(kVar, "0", 1);
  CHECK(env_bool(kVar, false) == false);
  CHECK(env_bool(kVar, true) == false);

  // "1" and other positive integers -> true regardless of default
  setenv(kVar, "1", 1);
  CHECK(env_bool(kVar, false) == true);
  CHECK(env_bool(kVar, true) == true);

  setenv(kVar, "2", 1);
  CHECK(env_bool(kVar, false) == true);
  CHECK(env_bool(kVar, true) == true);

  // Negative integers -> true (non-zero integer) regardless of default
  setenv(kVar, "-1", 1);
  CHECK(env_bool(kVar, false) == true);
  CHECK(env_bool(kVar, true) == true);

  setenv(kVar, "-42", 1);
  CHECK(env_bool(kVar, false) == true);
  CHECK(env_bool(kVar, true) == true);
}

void test_verbose_semantics() {
  ScopedEnvGuard g("MACSEEK_VERBOSE");

  // Unset -> preserves per-site default (default-ON in ds41.mm, default-OFF in main.cpp / experts.mm)
  CHECK(env_bool("MACSEEK_VERBOSE", true) == true);
  CHECK(env_bool("MACSEEK_VERBOSE", false) == false);

  // Empty -> preserves per-site default
  setenv("MACSEEK_VERBOSE", "", 1);
  CHECK(env_bool("MACSEEK_VERBOSE", true) == true);
  CHECK(env_bool("MACSEEK_VERBOSE", false) == false);

  // 0 -> disables verbose output everywhere
  setenv("MACSEEK_VERBOSE", "0", 1);
  CHECK(env_bool("MACSEEK_VERBOSE", true) == false);
  CHECK(env_bool("MACSEEK_VERBOSE", false) == false);

  // 1 and negative -> enables verbose output everywhere
  setenv("MACSEEK_VERBOSE", "1", 1);
  CHECK(env_bool("MACSEEK_VERBOSE", true) == true);
  CHECK(env_bool("MACSEEK_VERBOSE", false) == true);

  setenv("MACSEEK_VERBOSE", "-1", 1);
  CHECK(env_bool("MACSEEK_VERBOSE", true) == true);
  CHECK(env_bool("MACSEEK_VERBOSE", false) == true);
}

}  // namespace

int main() {
  test_env_int();
  test_env_f();
  test_env_str();
  test_env_bool();
  test_verbose_semantics();
  printf("test_env: all checks OK\n");
  return 0;
}
