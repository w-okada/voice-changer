// rvc-native: identity of a model file by its content, for cache keys (compiled plans, graphs kept in memory).
// file_fingerprint(path) = "<size>-<64-bit hash of the whole content>".  Reading and hashing a whole model file
// takes noticeable time, so the result is remembered per process, keyed by what the file system says about the file (path,
// size, time of modification and, where available, inode and time of status change).  A file replaced under the same
// path gets a new fingerprint even when its size and time of modification were kept: replacing a file changes the
// inode or the time of status change, and a cache on disk never depends on anything but the content hash.
// On Windows only path, size and time of modification are available to the per-process table.
// Clean-room.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace rvcn {

// 64-bit hash of a byte stream, four interleaved multiply-xorshift lanes over 8-byte words (not cryptographic).
class FastHash {
 public:
  void update(const uint8_t* p, size_t n) {
    total_ += n;
    if (fill_) {
      const size_t take = std::min(n, sizeof buf_ - fill_);
      std::memcpy(buf_ + fill_, p, take);
      fill_ += take;
      p += take;
      n -= take;
      if (fill_ < sizeof buf_) return;
      block(buf_);
      fill_ = 0;
    }
    for (; n >= 32; p += 32, n -= 32) block(p);
    std::memcpy(buf_, p, n);
    fill_ = n;
  }
  uint64_t finish() {
    if (fill_) {
      std::memset(buf_ + fill_, 0, sizeof buf_ - fill_);
      block(buf_);
      fill_ = 0;
    }
    uint64_t h = total_ * 0x9E3779B97F4A7C15ull;
    for (uint64_t l : lane_) h = mix(h ^ l);
    return h;
  }

 private:
  static uint64_t mix(uint64_t x) {
    x *= 0xFF51AFD7ED558CCDull;
    x ^= x >> 33;
    x *= 0xC4CEB9FE1A85EC53ull;
    x ^= x >> 29;
    return x;
  }
  void block(const uint8_t* p) {
    uint64_t w[4];
    std::memcpy(w, p, 32);
    for (int i = 0; i < 4; ++i) {
      uint64_t x = (lane_[i] ^ w[i]) * 0x9E3779B97F4A7C15ull;
      lane_[i] = (x << 27 | x >> 37) + 0x165667B19E3779F9ull;
    }
  }
  uint64_t lane_[4] = {0x243F6A8885A308D3ull, 0x13198A2E03707344ull, 0xA4093822299F31D0ull, 0x082EFA98EC4E6C89ull};
  uint8_t buf_[32];
  size_t fill_ = 0;
  uint64_t total_ = 0;
};

// Throws when the file cannot be read.
inline std::string file_fingerprint(const std::string& path) {
  namespace fs = std::filesystem;
  static std::mutex m;
  static std::map<std::string, std::string> known;
  std::error_code ec;
  const auto size = fs::file_size(path, ec);
  if (ec) throw std::runtime_error("cannot read " + path);
  std::string stamp = path + "|" + std::to_string(static_cast<unsigned long long>(size)) + "|" + std::to_string(static_cast<long long>(fs::last_write_time(path, ec).time_since_epoch().count()));
#if !defined(_WIN32)
  struct stat st {};
  if (::stat(path.c_str(), &st) == 0)
    stamp += "|" + std::to_string(uint64_t(st.st_ino)) + "|" + std::to_string(int64_t(st.st_ctim.tv_sec)) + "." + std::to_string(long(st.st_ctim.tv_nsec));
#endif
  {
    std::lock_guard<std::mutex> lock(m);
    auto it = known.find(stamp);
    if (it != known.end()) return it->second;
  }
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot read " + path);
  FastHash h;
  std::vector<uint8_t> buf(size_t(4) << 20);
  uint64_t n_total = 0;
  for (size_t n; (n = std::fread(buf.data(), 1, buf.size(), f)) > 0;) {
    h.update(buf.data(), n);
    n_total += n;
  }
  std::fclose(f);
  char hex[40];
  std::snprintf(hex, sizeof hex, "%llu-%016llx", static_cast<unsigned long long>(n_total), static_cast<unsigned long long>(h.finish()));
  std::lock_guard<std::mutex> lock(m);
  if (known.size() > 256) known.clear();
  known[stamp] = hex;
  return hex;
}

}  // namespace rvcn
