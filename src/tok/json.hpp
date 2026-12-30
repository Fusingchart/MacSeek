#pragma once
// Minimal JSON value + parser + serializer (dependency-free).
// - Objects keep insertion order (needed: tool schemas are re-serialized in the caller's key order).
// - dump() reproduces Python's json.dumps(v, ensure_ascii=False) byte-for-byte (", " / ": " separators,
//   Python float repr, \uXXXX only for control chars), which is what DeepSeek's encoding.py uses.
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ms::json {

enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };

class Value {
 public:
  using Array = std::vector<Value>;
  using Object = std::vector<std::pair<std::string, Value>>;

  Value() = default;
  Value(std::nullptr_t) {}
  Value(bool b) : v_(std::in_place_type<bool>, b) {}
  Value(int v) : Value((long long)v) {}
  Value(long v) : Value((long long)v) {}
  Value(long long v);
  Value(double v);
  Value(const char* s) : v_(std::in_place_type<std::string>, s) {}
  Value(std::string s) : v_(std::in_place_type<std::string>, std::move(s)) {}
  Value(std::string_view s) : v_(std::in_place_type<std::string>, s) {}
  static Value array() { Value v; v.v_.emplace<Array>(); return v; }
  static Value object() { Value v; v.v_.emplace<Object>(); return v; }
  // Number with explicit Python-style text (e.g. integer literal kept verbatim).
  static Value number_text(std::string text, double v, bool is_int);

  Type type() const {
    switch (v_.index()) {
      case 0: return Type::Null;
      case 1: return Type::Bool;
      case 2:
      case 3:
      case 4: return Type::Number;
      case 5: return Type::String;
      case 6: return Type::Array;
      case 7: return Type::Object;
    }
    return Type::Null;
  }
  bool is_null() const { return std::holds_alternative<std::monostate>(v_); }
  bool is_bool() const { return std::holds_alternative<bool>(v_); }
  bool is_number() const { return type() == Type::Number; }
  bool is_int() const { return std::holds_alternative<int64_t>(v_) || std::holds_alternative<BigInt>(v_); }
  bool is_string() const { return std::holds_alternative<std::string>(v_); }
  bool is_array() const { return std::holds_alternative<Array>(v_); }
  bool is_object() const { return std::holds_alternative<Object>(v_); }
  // Python truthiness (None/False/0/""/[]/{} are falsy).
  bool truthy() const;

  bool as_bool(bool d = false) const {
    if (const auto* b = std::get_if<bool>(&v_)) return *b;
    return d;
  }
  double as_double(double d = 0) const;
  long long as_int(long long d = 0) const;
  // Strict integer extraction: requires a finite number with zero fractional part within [min_val, max_val].
  template <typename Int = long long>
  bool try_as_int(Int& out,
                  Int min_val = std::numeric_limits<Int>::min(),
                  Int max_val = std::numeric_limits<Int>::max()) const {
    static_assert(std::is_integral_v<Int> && !std::is_same_v<Int, bool>);
    if (const auto* iv = std::get_if<int64_t>(&v_)) {
      if constexpr (std::is_signed_v<Int>) {
        if (*iv < static_cast<int64_t>(min_val) || *iv > static_cast<int64_t>(max_val)) return false;
        out = static_cast<Int>(*iv);
        return true;
      } else {
        if (*iv < 0) return false;
        const uint64_t uv = static_cast<uint64_t>(*iv);
        if (uv < static_cast<uint64_t>(min_val) || uv > static_cast<uint64_t>(max_val)) return false;
        out = static_cast<Int>(uv);
        return true;
      }
    }
    if (const auto* bi = std::get_if<BigInt>(&v_)) {
      if (bi->text.empty()) return false;
      Int v = 0;
      const char* beg = bi->text.data();
      const char* end = beg + bi->text.size();
      auto res = std::from_chars(beg, end, v);
      if (res.ec != std::errc() || res.ptr != end || v < min_val || v > max_val) return false;
      out = v;
      return true;
    }
    const auto* dv = std::get_if<double>(&v_);
    if (!dv) return false;
    const double n = *dv;
    if (!std::isfinite(n) || std::trunc(n) != n) return false;
    if constexpr (std::is_signed_v<Int>) {
      const double lo = static_cast<double>(std::numeric_limits<Int>::min());
      if constexpr (sizeof(Int) >= 8) {
        if (n < lo || n >= 9223372036854775808.0) return false;
      } else {
        if (n < lo || n > static_cast<double>(std::numeric_limits<Int>::max())) return false;
      }
    } else {
      if constexpr (sizeof(Int) >= 8) {
        if (n < 0.0 || n >= 18446744073709551616.0) return false;
      } else {
        if (n < 0.0 || n > static_cast<double>(std::numeric_limits<Int>::max())) return false;
      }
    }
    const Int v = static_cast<Int>(n);
    if (v < min_val || v > max_val) return false;
    out = v;
    return true;
  }
  const std::string& str() const;  // string value (empty if not a string)
  std::string as_string(const std::string& d = "") const {
    if (const auto* s = std::get_if<std::string>(&v_)) return *s;
    return d;
  }
  std::string num_text() const;

  // arrays
  const Array& arr() const;
  Array& arr();
  size_t size() const {
    if (const auto* a = std::get_if<Array>(&v_)) return a->size();
    if (const auto* o = std::get_if<Object>(&v_)) return o->size();
    return 0;
  }
  const Value& operator[](size_t i) const { return arr()[i]; }
  void push_back(Value v) {
    if (is_null()) v_.emplace<Array>();
    if (auto* a = std::get_if<Array>(&v_)) a->push_back(std::move(v));
  }

  // objects
  const Object& obj() const;
  Object& obj();
  const Value* find(std::string_view k) const;  // nullptr if missing (or not an object)
  Value* find(std::string_view k);
  bool has(std::string_view k) const { return find(k) != nullptr; }
  // missing key -> shared null value
  const Value& operator[](std::string_view k) const;
  const Value& get(std::string_view k) const { return (*this)[k]; }
  void set(std::string_view k, Value v);  // replace in place or append
  void erase(std::string_view k);

  std::string dump() const;  // Python json.dumps(ensure_ascii=False) compatible
  void dump_to(std::string& out) const;

 private:
  struct BigInt {
    std::string text;
  };
  using Storage = std::variant<std::monostate, bool, int64_t, double, BigInt, std::string, Array, Object>;
  Storage v_;
};

struct ParseOptions {
  bool allow_non_finite = false;  // allow NaN / Infinity / -Infinity (non-RFC 8259)
  int max_depth = 128;
  size_t max_nodes = 300000;
  size_t max_object_keys = 16384;
};

// Parse JSON text. On error returns false and sets *err (with byte offset).
bool parse(std::string_view text, Value& out, std::string* err = nullptr, const ParseOptions& opt = {});
Value parse_or_null(std::string_view text);

// Python repr() of a float, e.g. 1.0, 0.1, 1e-05, 1e+16, inf.
std::string py_float_repr(double v);
// JSON string literal (with quotes) in Python ensure_ascii=False style.
void dump_string(std::string& out, std::string_view s);

}  // namespace ms::json
