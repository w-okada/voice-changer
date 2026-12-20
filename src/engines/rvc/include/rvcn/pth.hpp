// rvc-native: reader for PyTorch zip checkpoints (.pth) holding an RVC inference model.
// Clean-room implementation. No third-party code.
//
// The pickle stream is interpreted by a restricted virtual machine: no code is ever
// executed, only an allow-list of globals is accepted, and every size is bounded.
//
// Supported:  zip with STORED entries (no compression, no zip64, no encryption),
//             pickle protocol 2..5 opcodes listed in `Pickle::run`,
//             globals: collections.OrderedDict, torch._utils._rebuild_tensor_v2,
//                      torch._utils._rebuild_parameter, torch.<T>Storage.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace rvcn::pth {

struct Limits {
  size_t max_file_bytes = size_t(2) << 30;
  size_t max_zip_entries = 20000;
  size_t max_pickle_bytes = size_t(64) << 20;
  size_t max_ops = 20'000'000;
  size_t max_stack = 100'000;
  size_t max_objects = 4'000'000;
  size_t max_memo = 4'000'000;
  size_t max_string = size_t(1) << 20;
  size_t max_dims = 8;
  size_t max_tensor_elems = size_t(1) << 31;
  // false: any global outside the allow-list is an error.
  // true : such a global becomes an inert `Opaque` placeholder; calling it (REDUCE / NEWOBJ),
  //        building it (BUILD) or filling it (SETITEMS / APPENDS) yields / keeps a placeholder and
  //        the arguments are dropped.  Nothing is imported or executed either way; tensors can
  //        still only be created by the exact allow-listed torch._utils._rebuild_tensor_v2.
  bool allow_opaque = false;
};

[[noreturn]] inline void fail(const std::string& m) { throw std::runtime_error("pth: " + m); }

enum class DType { F16, F32, F64, I64, I32, I16, I8, U8, Bool };
inline size_t dtype_size(DType d) {
  switch (d) {
    case DType::F16: case DType::I16: return 2;
    case DType::F32: case DType::I32: return 4;
    case DType::F64: case DType::I64: return 8;
    default: return 1;
  }
}

struct Tensor {
  DType dtype = DType::F32;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;  // points into Checkpoint::file
  size_t numel = 0;
};

enum class Kind : uint8_t { None, Bool, Int, Float, Str, Tuple, List, Dict, Global, Storage, Tensor, Opaque };

struct Obj {
  Kind kind = Kind::None;
  int64_t i = 0;
  double f = 0;
  std::string s;           // Str / Global ("module name") / Storage key
  std::vector<int> items;  // Tuple / List elements, Dict alternating key,value
  DType dtype = DType::F32;  // Storage / Tensor
  Tensor tensor;
};

struct ZipEntry {
  size_t offset = 0, size = 0;
};

class Checkpoint {
 public:
  std::vector<uint8_t> file;
  std::map<std::string, ZipEntry> entries;
  std::string prefix;  // archive root directory
  std::vector<Obj> objs;
  int root = -1;
  Limits lim;

  explicit Checkpoint(const std::string& path, Limits l = {}) : lim(l) {
    read_file(path);
    parse_zip();
    locate_pickle();
    Pickle(*this).run();
  }

  const Obj& at(int h) const { return objs[size_t(h)]; }
  // dict lookup by string key; -1 if absent
  int get(int dict, const std::string& key) const {
    const Obj& d = at(dict);
    if (d.kind != Kind::Dict) fail("not a dict");
    for (size_t k = 0; k + 1 < d.items.size(); k += 2) {
      const Obj& ko = at(d.items[k]);
      if (ko.kind == Kind::Str && ko.s == key) return d.items[k + 1];
    }
    return -1;
  }

 private:
  size_t pkl_off_ = 0, pkl_size_ = 0;

  void read_file(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) fail("cannot open " + path);
    std::fseek(fp, 0, SEEK_END);
    long n = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (n < 22 || size_t(n) > lim.max_file_bytes) {
      std::fclose(fp);
      fail("file size out of range");
    }
    file.resize(size_t(n));
    size_t got = std::fread(file.data(), 1, size_t(n), fp);
    std::fclose(fp);
    if (got != size_t(n)) fail("short read");
  }
  uint32_t u16(size_t o) const {
    if (o + 2 > file.size()) fail("zip: truncated");
    return uint32_t(file[o]) | uint32_t(file[o + 1]) << 8;
  }
  uint32_t u32(size_t o) const {
    if (o + 4 > file.size()) fail("zip: truncated");
    return uint32_t(file[o]) | uint32_t(file[o + 1]) << 8 | uint32_t(file[o + 2]) << 16 | uint32_t(file[o + 3]) << 24;
  }
  void parse_zip() {
    const size_t n = file.size();
    size_t eocd = n;
    const size_t lo = n > 22 + 65535 ? n - 22 - 65535 : 0;
    for (size_t o = n - 22 + 1; o-- > lo;)
      if (u32(o) == 0x06054b50) {
        eocd = o;
        break;
      }
    if (eocd == n) fail("zip: end-of-central-directory not found (not a zip checkpoint?)");
    const uint32_t count = u16(eocd + 10);
    const uint32_t cd_size = u32(eocd + 12);
    const uint32_t cd_off = u32(eocd + 16);
    if (count == 0xFFFF || cd_off == 0xFFFFFFFFu || cd_size == 0xFFFFFFFFu) fail("zip64 archives are not supported");
    if (count > lim.max_zip_entries) fail("zip: too many entries");
    if (size_t(cd_off) + cd_size > n) fail("zip: central directory out of range");
    size_t o = cd_off;
    for (uint32_t i = 0; i < count; ++i) {
      if (u32(o) != 0x02014b50) fail("zip: bad central directory entry");
      const uint32_t flags = u16(o + 8), method = u16(o + 10);
      const uint32_t csize = u32(o + 20), usize = u32(o + 24);
      const uint32_t nlen = u16(o + 28), xlen = u16(o + 30), clen = u16(o + 32);
      const uint32_t lho = u32(o + 42);
      if (o + 46 + nlen > n) fail("zip: truncated name");
      std::string name(reinterpret_cast<const char*>(&file[o + 46]), nlen);
      if (flags & 1) fail("zip: encrypted entry");
      if (method != 0) fail("zip: compressed entry '" + name + "' (only STORED is supported)");
      if (csize != usize || csize == 0xFFFFFFFFu || lho == 0xFFFFFFFFu) fail("zip: unsupported entry sizes");
      if (u32(lho) != 0x04034b50) fail("zip: bad local header");
      const size_t data = size_t(lho) + 30 + u16(lho + 26) + u16(lho + 28);
      if (data + usize > n) fail("zip: entry data out of range");
      entries[name] = ZipEntry{data, usize};
      o += 46 + size_t(nlen) + xlen + clen;
    }
  }
  void locate_pickle() {
    for (auto& [name, e] : entries) {
      const std::string suffix = "/data.pkl";
      if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        prefix = name.substr(0, name.size() - suffix.size());
        pkl_off_ = e.offset;
        pkl_size_ = e.size;
      }
    }
    if (prefix.empty()) fail("data.pkl not found");
    if (pkl_size_ > lim.max_pickle_bytes) fail("pickle too large");
    auto bo = entries.find(prefix + "/byteorder");
    if (bo != entries.end()) {
      std::string v(reinterpret_cast<const char*>(&file[bo->second.offset]), bo->second.size);
      if (v != "little") fail("unsupported byte order: " + v);
    }
  }

  // ----- restricted pickle VM -----
  struct Pickle {
    Checkpoint& c;
    const uint8_t* p;
    const uint8_t* end;
    std::vector<int> stack;
    std::vector<size_t> marks;
    std::vector<int> memo;
    size_t ops = 0;

    explicit Pickle(Checkpoint& cp) : c(cp), p(&cp.file[cp.pkl_off_]), end(p + cp.pkl_size_) {}

    const uint8_t* take(size_t n) {
      if (size_t(end - p) < n) fail("pickle: truncated");
      const uint8_t* r = p;
      p += n;
      return r;
    }
    uint64_t le(size_t n) {
      const uint8_t* b = take(n);
      uint64_t v = 0;
      for (size_t i = 0; i < n; ++i) v |= uint64_t(b[i]) << (8 * i);
      return v;
    }
    int mk(Kind k) {
      if (c.objs.size() >= c.lim.max_objects) fail("pickle: too many objects");
      c.objs.emplace_back();
      c.objs.back().kind = k;
      return int(c.objs.size() - 1);
    }
    void push(int h) {
      if (stack.size() >= c.lim.max_stack) fail("pickle: stack too deep");
      stack.push_back(h);
    }
    int pop() {
      if (stack.empty() || (!marks.empty() && stack.size() <= marks.back())) fail("pickle: stack underflow");
      int h = stack.back();
      stack.pop_back();
      return h;
    }
    int top() {
      if (stack.empty()) fail("pickle: stack underflow");
      return stack.back();
    }
    std::vector<int> pop_mark() {
      if (marks.empty()) fail("pickle: no mark");
      size_t m = marks.back();
      marks.pop_back();
      std::vector<int> v(stack.begin() + ptrdiff_t(m), stack.end());
      stack.resize(m);
      return v;
    }
    void push_int(int64_t v) {
      int h = mk(Kind::Int);
      c.objs[size_t(h)].i = v;
      push(h);
    }
    void push_str(size_t n) {
      if (n > c.lim.max_string) fail("pickle: string too long");
      const uint8_t* b = take(n);
      int h = mk(Kind::Str);
      c.objs[size_t(h)].s.assign(reinterpret_cast<const char*>(b), n);
      push(h);
    }
    std::string line() {
      const uint8_t* b = p;
      while (p < end && *p != '\n') ++p;
      if (p == end) fail("pickle: truncated");
      std::string s(reinterpret_cast<const char*>(b), size_t(p - b));
      ++p;
      if (s.size() > 256) fail("pickle: global name too long");
      return s;
    }
    void push_global(const std::string& mod, const std::string& name) {
      static const char* const allowed[] = {
          "collections OrderedDict",    "torch._utils _rebuild_tensor_v2", "torch._utils _rebuild_parameter",
          "torch HalfStorage",          "torch FloatStorage",              "torch DoubleStorage",
          "torch LongStorage",          "torch IntStorage",                "torch ShortStorage",
          "torch CharStorage",          "torch ByteStorage",               "torch BoolStorage"};
      const std::string full = mod + " " + name;
      bool ok = false;
      for (const char* a : allowed) ok = ok || full == a;
      if (!ok && !c.lim.allow_opaque) fail("pickle: global '" + full + "' is not allowed");
      int h = mk(ok ? Kind::Global : Kind::Opaque);
      c.objs[size_t(h)].s = full;
      push(h);
    }
    void memo_put(size_t idx) {
      if (idx >= c.lim.max_memo) fail("pickle: memo index too large");
      if (memo.size() <= idx) memo.resize(idx + 1, -1);
      memo[idx] = top();
    }
    void memo_get(size_t idx) {
      if (idx >= memo.size() || memo[idx] < 0) fail("pickle: bad memo reference");
      push(memo[idx]);
    }
    int64_t as_int(int h) {
      const Obj& o = c.objs[size_t(h)];
      if (o.kind != Kind::Int && o.kind != Kind::Bool) fail("pickle: expected int");
      return o.i;
    }
    static DType storage_dtype(const std::string& g) {
      if (g == "torch HalfStorage") return DType::F16;
      if (g == "torch FloatStorage") return DType::F32;
      if (g == "torch DoubleStorage") return DType::F64;
      if (g == "torch LongStorage") return DType::I64;
      if (g == "torch IntStorage") return DType::I32;
      if (g == "torch ShortStorage") return DType::I16;
      if (g == "torch CharStorage") return DType::I8;
      if (g == "torch ByteStorage") return DType::U8;
      if (g == "torch BoolStorage") return DType::Bool;
      fail("pickle: not a storage type: " + g);
    }
    void persid() {
      const int h = pop();
      const Obj t = c.objs[size_t(h)];
      if (t.kind != Kind::Tuple || t.items.size() != 5) fail("pickle: bad persistent id");
      const Obj& tag = c.objs[size_t(t.items[0])];
      const Obj& ty = c.objs[size_t(t.items[1])];
      const Obj& key = c.objs[size_t(t.items[2])];
      if (tag.kind != Kind::Str || tag.s != "storage" || ty.kind != Kind::Global || key.kind != Kind::Str)
        fail("pickle: bad persistent id");
      for (char ch : key.s)
        if (ch < '0' || ch > '9') fail("pickle: bad storage key");
      const int64_t numel = as_int(t.items[4]);
      const DType dt = storage_dtype(ty.s);
      auto it = c.entries.find(c.prefix + "/data/" + key.s);
      if (it == c.entries.end()) fail("pickle: storage '" + key.s + "' missing from archive");
      if (numel < 0 || size_t(numel) > c.lim.max_tensor_elems || size_t(numel) * dtype_size(dt) != it->second.size)
        fail("pickle: storage '" + key.s + "' size mismatch");
      int s = mk(Kind::Storage);
      Obj& so = c.objs[size_t(s)];
      so.dtype = dt;
      so.i = numel;
      so.tensor.data = &c.file[it->second.offset];
      push(s);
    }
    void reduce() {
      const int args_h = pop();
      const int fn_h = pop();
      if (c.objs[size_t(fn_h)].kind == Kind::Opaque) {  // inert placeholder, arguments dropped
        push(mk(Kind::Opaque));
        return;
      }
      const Obj fn = c.objs[size_t(fn_h)];
      const Obj args = c.objs[size_t(args_h)];
      if (fn.kind != Kind::Global || args.kind != Kind::Tuple) fail("pickle: bad REDUCE");
      if (fn.s == "collections OrderedDict") {
        if (!args.items.empty()) fail("pickle: OrderedDict with arguments is not supported");
        push(mk(Kind::Dict));
      } else if (fn.s == "torch._utils _rebuild_tensor_v2") {
        if (args.items.size() < 5) fail("pickle: bad _rebuild_tensor_v2");
        const Obj& st = c.objs[size_t(args.items[0])];
        const Obj& size = c.objs[size_t(args.items[2])];
        const Obj& stride = c.objs[size_t(args.items[3])];
        if (st.kind != Kind::Storage || size.kind != Kind::Tuple || stride.kind != Kind::Tuple ||
            size.items.size() != stride.items.size() || size.items.size() > c.lim.max_dims)
          fail("pickle: bad _rebuild_tensor_v2 arguments");
        const int64_t off = as_int(args.items[1]);
        Tensor t;
        t.dtype = st.dtype;
        size_t numel = 1;
        for (int d : size.items) {
          const int64_t v = as_int(d);
          if (v < 0 || size_t(v) > c.lim.max_tensor_elems) fail("pickle: bad tensor size");
          numel *= size_t(v);
          if (numel > c.lim.max_tensor_elems) fail("pickle: tensor too large");
          t.shape.push_back(v);
        }
        int64_t expect = 1;  // only contiguous tensors
        for (size_t d = size.items.size(); d-- > 0;) {
          if (numel > 0 && t.shape[d] > 1 && as_int(stride.items[d]) != expect)
            fail("pickle: non-contiguous tensor");
          expect *= t.shape[d];
        }
        if (off < 0 || size_t(off) + numel > size_t(st.i)) fail("pickle: tensor exceeds its storage");
        t.numel = numel;
        t.data = st.tensor.data + size_t(off) * dtype_size(t.dtype);
        int h = mk(Kind::Tensor);
        c.objs[size_t(h)].tensor = std::move(t);
        push(h);
      } else if (fn.s == "torch._utils _rebuild_parameter") {
        if (args.items.empty() || c.objs[size_t(args.items[0])].kind != Kind::Tensor)
          fail("pickle: bad _rebuild_parameter");
        push(args.items[0]);
      } else {
        fail("pickle: '" + fn.s + "' is not callable here");
      }
    }
    void set_items(int dict, const std::vector<int>& kv) {
      Obj& d = c.objs[size_t(dict)];
      if (d.kind == Kind::Opaque) return;
      if (d.kind != Kind::Dict || kv.size() % 2) fail("pickle: bad SETITEMS");
      d.items.insert(d.items.end(), kv.begin(), kv.end());
    }
    void append(int list, const std::vector<int>& v) {
      Obj& l = c.objs[size_t(list)];
      if (l.kind == Kind::Opaque) return;
      if (l.kind != Kind::List) fail("pickle: bad APPEND");
      l.items.insert(l.items.end(), v.begin(), v.end());
    }
    void tuple(std::vector<int> v) {
      int h = mk(Kind::Tuple);
      c.objs[size_t(h)].items = std::move(v);
      push(h);
    }

    void run() {
      for (;;) {
        if (++ops > c.lim.max_ops) fail("pickle: too many opcodes");
        const uint8_t op = *take(1);
        switch (op) {
          case 0x80: { uint8_t v = *take(1); if (v < 2 || v > 5) fail("pickle: unsupported protocol"); break; }
          case 0x95: take(8); break;  // FRAME
          case '(': marks.push_back(stack.size()); break;
          case '.': {
            if (stack.size() != 1) fail("pickle: bad final stack");
            c.root = stack.back();
            return;
          }
          case 'N': push(mk(Kind::None)); break;
          case 0x88: case 0x89: { int h = mk(Kind::Bool); c.objs[size_t(h)].i = op == 0x88; push(h); break; }
          case 'K': push_int(int64_t(le(1))); break;
          case 'M': push_int(int64_t(le(2))); break;
          case 'J': push_int(int64_t(int32_t(le(4)))); break;
          case 0x8a: {  // LONG1
            const size_t n = *take(1);
            if (n > 8) fail("pickle: integer too large");
            uint64_t v = le(n);
            if (n > 0 && n < 8 && (v >> (8 * n - 1)) & 1) v |= ~uint64_t(0) << (8 * n);
            push_int(int64_t(v));
            break;
          }
          case 'G': {
            const uint8_t* b = take(8);
            uint64_t v = 0;
            for (int i = 0; i < 8; ++i) v = v << 8 | b[i];
            int h = mk(Kind::Float);
            std::memcpy(&c.objs[size_t(h)].f, &v, 8);
            push(h);
            break;
          }
          case 'X': push_str(size_t(le(4))); break;
          case 0x8c: push_str(size_t(le(1))); break;
          case 'U': push_str(size_t(le(1))); break;
          case 'T': push_str(size_t(le(4))); break;
          case ')': tuple({}); break;
          case 't': tuple(pop_mark()); break;
          case 0x85: { int a = pop(); tuple({a}); break; }
          case 0x86: { int b = pop(), a = pop(); tuple({a, b}); break; }
          case 0x87: { int d = pop(), b = pop(), a = pop(); tuple({a, b, d}); break; }
          case ']': push(mk(Kind::List)); break;
          case '}': push(mk(Kind::Dict)); break;
          case 'a': { int v = pop(); append(top(), {v}); break; }
          case 'e': { auto v = pop_mark(); append(top(), v); break; }
          case 's': { int v = pop(), k = pop(); set_items(top(), {k, v}); break; }
          case 'u': { auto v = pop_mark(); set_items(top(), v); break; }
          case 'q': memo_put(size_t(le(1))); break;
          case 'r': memo_put(size_t(le(4))); break;
          case 0x94: memo_put(memo.size()); break;
          case 'h': memo_get(size_t(le(1))); break;
          case 'j': memo_get(size_t(le(4))); break;
          case 'c': { std::string m = line(); std::string n = line(); push_global(m, n); break; }
          case 0x93: {
            int n = pop(), m = pop();
            const Obj& mo = c.objs[size_t(m)];
            const Obj& no = c.objs[size_t(n)];
            if (mo.kind != Kind::Str || no.kind != Kind::Str) fail("pickle: bad STACK_GLOBAL");
            push_global(std::string(mo.s), std::string(no.s));
            break;
          }
          case 'R': reduce(); break;
          case 'Q': persid(); break;
          case 'b': {  // BUILD: only "attach attributes to an OrderedDict" (state_dict._metadata); state is dropped
            pop();
            const Kind tk = c.objs[size_t(top())].kind;
            if (tk != Kind::Dict && tk != Kind::Opaque) fail("pickle: BUILD on unsupported object");
            break;
          }
          case 0x81: case 0x92: {  // NEWOBJ / NEWOBJ_EX: only for placeholders
            if (op == 0x92) pop();
            pop();
            const int cls = pop();
            if (c.objs[size_t(cls)].kind != Kind::Opaque) fail("pickle: NEWOBJ on unsupported class");
            push(mk(Kind::Opaque));
            break;
          }
          default: {
            char buf[64];
            std::snprintf(buf, sizeof buf, "pickle: unsupported opcode 0x%02x", op);
            fail(buf);
          }
        }
      }
    }
  };
};

}  // namespace rvcn::pth
