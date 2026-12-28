// metalc [--metallib <out.metallib>] <out.metal> <src1.metal> ... : bundle Metal sources (inline local
// #include "x.h" once each), compile-check with newLibraryWithSource (Metal 4.0, fast math), write out.metal,
// and optionally precompile out.metallib via `xcrun metal` + `xcrun metallib`.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
static std::set<std::string> seen;
static bool inline_file(const std::string& path, std::string& out) {
  std::ifstream f(path); if (!f) { fprintf(stderr, "metalc: cannot read %s\n", path.c_str()); return false; }
  std::string dir = path.substr(0, path.find_last_of('/') + 1), line;
  out += "// ---- " + path + "\n";
  int ln = 0;
  while (std::getline(f, line)) {
    ln++;
    size_t a = line.find("#include \"");
    if (a != std::string::npos && line.find_first_not_of(" \t") == a) {
      size_t b = line.find('"', a + 10);
      std::string inc = dir + line.substr(a + 10, b - a - 10);
      if (!seen.count(inc)) { seen.insert(inc); if (!inline_file(inc, out)) return false; }
      out += "#line " + std::to_string(ln + 1) + " \"" + path + "\"\n";
      continue;
    }
    if (line.find("#pragma once") != std::string::npos) { out += "\n"; continue; }
    out += line + "\n";
  }
  return true;
}
static int run_xcrun(NSArray<NSString*>* args, bool quiet = false) {
  NSTask* task = [NSTask new];
  task.executableURL = [NSURL fileURLWithPath:@"/usr/bin/xcrun"];
  task.arguments = args;
  if (quiet) {
    task.standardOutput = [NSFileHandle fileHandleWithNullDevice];
    task.standardError = [NSFileHandle fileHandleWithNullDevice];
  }
  NSError* err = nil;
  if (![task launchAndReturnError:&err]) return -1;
  [task waitUntilExit];
  return task.terminationStatus;
}
int main(int argc, char** argv) {
  @autoreleasepool {
    std::string metallib_out;
    int argi = 1;
    if (argi + 2 <= argc && std::strcmp(argv[argi], "--metallib") == 0) {
      metallib_out = argv[argi + 1];
      argi += 2;
    }
    if (argc - argi < 2) {
      fprintf(stderr, "usage: metalc [--metallib out.metallib] out.metal srcs...\n");
      return 2;
    }
    const std::string out_metal = argv[argi++];
    std::string bundle;
    for (int i = argi; i < argc; i++) {
      std::string p = argv[i];
      seen.insert(p);
      bundle += "#line 1 \"" + p + "\"\n";
      if (!inline_file(p, bundle)) return 1;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion4_0;
    o.mathMode = MTLMathModeFast;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:bundle.c_str()] options:o error:&err];
    if (!lib) { fprintf(stderr, "metalc: compile FAILED:\n%s\n", err.localizedDescription.UTF8String); return 1; }
    if (err) fprintf(stderr, "metalc: warnings:\n%s\n", err.localizedDescription.UTF8String);
    {
      std::ofstream out(out_metal, std::ios::binary | std::ios::trunc);
      out << bundle;
      if (!out.good()) { fprintf(stderr, "metalc: failed writing %s\n", out_metal.c_str()); return 1; }
    }
    printf("metalc: %lu kernels OK -> %s\n", (unsigned long)lib.functionNames.count, out_metal.c_str());

    if (!metallib_out.empty()) {
      const bool have_metal = run_xcrun(@[@"-sdk", @"macosx", @"-f", @"metal"], true) == 0;
      const bool have_metallib = run_xcrun(@[@"-sdk", @"macosx", @"-f", @"metallib"], true) == 0;
      if (!have_metal || !have_metallib) {
        fprintf(stderr, "metalc: error: --metallib requested (%s), but offline xcrun metal/metallib not found\n",
                metallib_out.c_str());
        return 1;
      }
      const std::string air_path = metallib_out + ".tmp." + std::to_string((long)getpid()) + ".air";
      const std::string tmp_lib = metallib_out + ".tmp." + std::to_string((long)getpid()) + ".metallib";
      NSString* ns_src = [NSString stringWithUTF8String:out_metal.c_str()];
      NSString* ns_air = [NSString stringWithUTF8String:air_path.c_str()];
      NSString* ns_tmp = [NSString stringWithUTF8String:tmp_lib.c_str()];
      int rc = run_xcrun(@[@"-sdk", @"macosx", @"metal", @"-std=metal4.0", @"-ffast-math",
                           @"-c", ns_src, @"-o", ns_air]);
      if (rc != 0) {
        unlink(air_path.c_str());
        fprintf(stderr, "metalc: offline `xcrun metal` failed (exit %d)\n", rc);
        return 1;
      }
      rc = run_xcrun(@[@"-sdk", @"macosx", @"metallib", ns_air, @"-o", ns_tmp]);
      unlink(air_path.c_str());
      if (rc != 0) {
        unlink(tmp_lib.c_str());
        fprintf(stderr, "metalc: offline `xcrun metallib` failed (exit %d)\n", rc);
        return 1;
      }
      if (rename(tmp_lib.c_str(), metallib_out.c_str()) != 0) {
        unlink(tmp_lib.c_str());
        fprintf(stderr, "metalc: failed renaming %s -> %s\n", tmp_lib.c_str(), metallib_out.c_str());
        return 1;
      }
      printf("metalc: precompiled -> %s\n", metallib_out.c_str());
    }
  }
  return 0;
}
