/* rvc-native: internal interface between the C API (src/rvcn_stream.cpp) and a window backend.
 * A window backend turns one 16 kHz inference window into the tail of the converted audio (model rate).
 * The CPU backend lives in the main library.  GPU backends are either compiled into the main library
 * (DirectML on Windows, Metal on macOS) or loaded at run time from a separate shared library
 * (TensorRT: librvcn_trt.so, so that a machine without TensorRT / CUDA can still run the CPU backend).
 * Plain C (function pointers, no C++ types): nothing but this struct crosses the library boundary.
 */
#ifndef RVCN_BACKEND_IFACE_H
#define RVCN_BACKEND_IFACE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define RVCN_BACKEND_IFACE_VERSION 5

typedef struct rvcn_backend_params {
  uint32_t struct_size;
  const char* synth_path;
  const char* hubert_path;
  const char* rmvpe_path; /* NULL or "": none */
  const char* cache_dir;  /* NULL or "": no cache */
  int32_t window_samples, block_samples, skip_head_frames;
  int32_t f0_mode;
  int32_t threads;
  const int32_t* cpus;
  int32_t n_cpus;
  int32_t spin_us;
  int32_t device;    /* GPU index; < 0: default */
  int32_t precision; /* RVCN_PRECISION_* */
  int32_t speaker;
  float pitch_semitones;
  uint64_t seed; /* 0: default */
  const char* index_path; /* NULL or "": no index */
  float index_ratio;      /* 0..1 */
  float protect;          /* 0..0.5 (0.5: off) */
  /* The last skip_tail_frames (10 ms) frames of the tail are right context only: the caller does not read them.
   * A backend may leave them out (out_samples shorter by that many frames) or ignore this and return the whole tail. */
  int32_t skip_tail_frames;
  /* CPU backend: not NULL = this causal HuBERT file replaces hubert_path, and the windows given to process_window
   * follow each other, each block_samples further (reset starts over).  Other backends do not read it. */
  const char* causal_hubert_path;
} rvcn_backend_params;

typedef struct rvcn_backend_instance {
  void* self;
  int32_t sample_rate, out_samples, frames, has_f0, n_speakers, samples_per_frame; /* out_samples: written per call */
  int32_t speaker_needs_rebuild; /* 1: the speaker is baked into the compiled graph (set_speaker fails) */
  double build_ms;
  char description[192]; /* resolved configuration, for logs */
  /* feature index (index_path given): */
  int32_t index_loaded;
  int32_t index_queries; /* frames searched per call */
  int64_t index_vectors, index_lists, index_bytes;
  double index_load_ms;
  /* ratio 0..1, protect 0..0.5; takes effect with the next process_window.  NULL: the backend has no index support. */
  int (*set_index)(void* self, float ratio, float protect);
  /* times: hubert_ms, f0_ms, synth_ms (0 when the backend cannot separate the stages), index_ms */
  int (*process_window)(void* self, const float* window, float* out, double* times, char* err, size_t errn);
  int (*reset)(void* self, char* err, size_t errn);
  /* The noise gate.  While it is closed the stream calls skip_window instead of process_window (same window, no
   * output; times as in process_window), and resume before the first process_window afterwards.  Both run on the audio
   * thread and must be quick: skip_window does only what the backend needs to follow the input, resume drops the
   * history that depends on the windows that were not converted.
   * NULL: skip_window does nothing, resume calls reset. */
  int (*skip_window)(void* self, const float* window, double* times, char* err, size_t errn);
  int (*resume)(void* self, char* err, size_t errn);
  int (*set_pitch)(void* self, float semitones);
  int (*set_speaker)(void* self, int32_t speaker, char* err, size_t errn);
  void (*destroy)(void* self);
} rvcn_backend_instance;

/* Returns RVCN_OK or a negative RVCN_ERR_* code; on failure `err` holds the message. */
typedef int (*rvcn_backend_create_fn)(const rvcn_backend_params* p, rvcn_backend_instance* out, char* err, size_t errn);

#ifdef __cplusplus
}
#endif
#endif
