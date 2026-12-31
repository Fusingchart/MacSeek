// Portable CPU-side arch capability predicates for engram and embedding row types.
#include "kernels/arch.hpp"

namespace ms::arch {

bool engram_row_supported(int gtype) {
  return gtype == 20 || gtype == 12 || gtype == 11 || gtype == 10 || gtype == 13 || gtype == 14 || gtype == 8 ||
         gtype == 30 || gtype == 43;
}

bool embed_supported(int gtype) {
  return gtype == 14 || gtype == 13 || gtype == 8 || gtype == 30 || gtype == 1;
}

}  // namespace ms::arch
