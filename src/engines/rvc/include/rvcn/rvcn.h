/* rvc-native C API (stable ABI for FFI; no C++ exception crosses this boundary).
 *
 * This header has two parts.
 *
 * 1. THE CORE API ("コア API"): the streaming API, rvcn_stream_* (plus rvcn_backend_*, rvcn_probe_*), in the second
 *    half of this file.  It is the conversion engine layer and nothing else: audio in, converted audio out, the same
 *    calls for the CPU / TensorRT / DirectML / Metal / ROCm backends.  Sample-rate conversion on both sides, splitting the
 *    input into chunks, the inference window, SOLA and the crossfade are inside.  Audio devices, networking and the
 *    management of a model list are NOT part of it.  The Rust wrapper (src/crates/rvcn) and other language
 *    bindings expose this API in the same shape, and every application (the server included) converts through it.
 *    Specification: docs/core_api.md (in src/engines/rvc).
 *
 * 2. The low-level window API: rvcn_create / rvcn_process_window / rvcn_process_block and friends, in the first half.
 *    NOT part of the core API.  CPU only, one inference window per call at 16 kHz, raw model output without SOLA /
 *    crossfade / resampling.  It is for measurements and for accuracy checks of the raw model output.
 *
 * Threading: one engine / stream = one inference thread (the caller) + (threads-1) pool workers.
 * Calls on the same engine / stream must not overlap.
 * All functions return RVCN_OK (0) or a negative error code; rvcn_last_error() gives the text.
 */
#ifndef RVCN_H
#define RVCN_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(RVCN_BUILD_SHARED)
#define RVCN_API __declspec(dllexport) /* building rvcn.dll: only the C API is exported */
#elif defined(_WIN32)
#define RVCN_API
#else
#define RVCN_API __attribute__((visibility("default")))
#endif

/* ABI version of this header; rvcn_abi_version() returns the one the library was built with.  It is raised by 1 with
 * every change after which existing callers no longer work as they are (see docs/core_api.md).  A binding compares
 * the two and refuses a library with a different version. */
#define RVCN_ABI_VERSION 7

/* RVCN_ERR_UNSUPPORTED: the backend is not part of this build / cannot be loaded on this machine, or the operation
 * needs the stream to be created again (e.g. speaker change on a GPU backend). */
enum { RVCN_OK = 0, RVCN_ERR_ARG = -1, RVCN_ERR_LOAD = -2, RVCN_ERR_RUNTIME = -3, RVCN_ERR_UNSUPPORTED = -4 };
enum { RVCN_F0_ROLLING = 0, RVCN_F0_FULL = 1 };
/* bit flags for rvcn_config.fp16_storage (weights kept in fp16, arithmetic is always fp32) */
enum { RVCN_FP16_HUBERT = 1, RVCN_FP16_RMVPE = 2, RVCN_FP16_SYNTH = 4 };

typedef struct rvcn_engine rvcn_engine;

typedef struct rvcn_config {
  uint32_t struct_size;     /* = sizeof(rvcn_config); set by rvcn_config_init */
  const char* synth_path;   /* RVC v2 model (.pth): with or without F0, 32 / 40 / 48 kHz (read from the file) */
  const char* hubert_path;  /* HuBERT base: fairseq hubert_base.pt (ContentVec) or a transformers pytorch_model.bin */
  const char* rmvpe_path;   /* rmvpe.pt; used only by models with F0 (may be NULL otherwise) */
  int32_t window_samples;   /* 16 kHz samples per inference window (context + chunk [+ joint]) */
  int32_t block_samples;    /* new 16 kHz samples per call (multiple of 160) */
  int32_t skip_head_frames; /* 10 ms frames dropped at the head of the output; output = the rest */
  int32_t f0_mode;          /* RVCN_F0_ROLLING (official realtime behaviour) or RVCN_F0_FULL; ignored without F0 */
  int32_t threads;          /* total threads including the caller (>= 1) */
  const int32_t* cpus;      /* optional: logical CPU for each thread, or NULL.  cpus[0] is applied to the
                               thread that calls rvcn_create (create the engine on the audio thread, or
                               pin that thread yourself); cpus[1..] are the pool workers. */
  int32_t n_cpus;
  int32_t spin_us;          /* workers busy-wait this long after a job before sleeping (<0: default 20000).
                               Workers that slept longer than ~15-20 ms restart slowly (CPU frequency), so
                               for periodic use pick about (period - inference time - 15 ms); 0 = sleep at once. */
  int32_t speaker;          /* speaker id */
  float pitch_semitones;
  uint32_t fp16_storage;    /* RVCN_FP16_* flags; default HUBERT | RMVPE */
  uint64_t seed;            /* noise generator seed (0: default) */
} rvcn_config;

typedef struct rvcn_info {
  int32_t sample_rate;      /* output sample rate of the model: 32000, 40000 or 48000 (RefineGAN: also 24000) */
  int32_t out_samples;      /* samples written by each process call = (frames - skip_head_frames) * samples_per_frame */
  int32_t frames;           /* synthesizer frames (10 ms) per window */
  int32_t hubert_frames;
  int32_t f0_samples;       /* 16 kHz samples fed to RMVPE per call (0 without F0) */
  int32_t n_speakers;
  uint64_t arena_bytes;     /* weights + activations owned by the engine */
  double load_ms_hubert, load_ms_rmvpe, load_ms_synth;
  int32_t has_f0;           /* 1: F0 model (RMVPE runs); 0: model without F0 (no RMVPE, pitch setting has no effect) */
  int32_t samples_per_frame; /* output samples per 10 ms frame = sample_rate / 100 */
} rvcn_info;

typedef struct rvcn_times {
  double hubert_ms, f0_ms, synth_ms, total_ms; /* last call */
  uint64_t calls;
} rvcn_times;

RVCN_API int rvcn_abi_version(void);
RVCN_API void rvcn_config_init(rvcn_config* cfg);
/* On failure *out is NULL and the message is available from rvcn_last_error(NULL). */
RVCN_API int rvcn_create(const rvcn_config* cfg, rvcn_engine** out);
RVCN_API void rvcn_destroy(rvcn_engine* e);
RVCN_API int rvcn_get_info(const rvcn_engine* e, rvcn_info* info);

/* window: window_samples floats (16 kHz mono).  out: capacity >= out_samples. */
RVCN_API int rvcn_process_window(rvcn_engine* e, const float* window, float* out, int32_t out_capacity);
/* Streaming form: block = block_samples new samples; the engine keeps the window (zero initial context). */
RVCN_API int rvcn_process_block(rvcn_engine* e, const float* block, float* out, int32_t out_capacity);
/* Clears the streaming window and the F0 history. */
RVCN_API int rvcn_reset(rvcn_engine* e);

RVCN_API int rvcn_set_pitch(rvcn_engine* e, float semitones); /* effective from the next call */
RVCN_API int rvcn_set_speaker(rvcn_engine* e, int32_t speaker);
RVCN_API int rvcn_get_times(const rvcn_engine* e, rvcn_times* t);
/* Thread-local message of the last failed call on this thread (e may be NULL). Never NULL. */
RVCN_API const char* rvcn_last_error(const rvcn_engine* e);

/* ===================================================================================================================
 * THE CORE API: streaming conversion, the same calls for every backend.            Specification: docs/core_api.md
 *
 *   in  (in_sample_rate, mono float32, any number of samples per call)
 *     -> [resample to 16 kHz] -> [collect chunk_sec] -> [window = context + chunk + crossfade + sola -> model]
 *     -> [SOLA + crossfade] -> [resample model rate -> out_sample_rate] -> [output queue]
 *   out (out_sample_rate, mono float32, as many samples as are ready and fit)
 *
 * Each conversion step ("chunk") consumes chunk_sec of input and yields chunk_sec of output; consecutive chunks join
 * without a seam.  rvcn_stream_process accepts ANY number of input samples: it keeps them until a chunk is complete,
 * converts every complete chunk at once, and writes what is ready.  Output that does not fit into the caller's buffer
 * stays in the stream and is returned by the following calls.  The result does not depend on how the input is split
 * into calls (CPU backend: bit-identical).
 *
 * Delay of the output against the input, apart from the time to collect a chunk and the processing time:
 *   rvcn_stream_info.latency_sec = crossfade_sec + sola_sec + delay of the two sample-rate converters.
 *
 * Threading: calls on one stream must not overlap; a stream may be moved between threads between calls, but GPU
 * backends are best created and used on one thread.  No C++ exception crosses the boundary.
 * =================================================================================================================== */
enum { RVCN_BACKEND_CPU = 0, RVCN_BACKEND_TENSORRT = 1, RVCN_BACKEND_DIRECTML = 2, RVCN_BACKEND_METAL = 3, RVCN_BACKEND_ROCM = 4, RVCN_BACKEND_COUNT = 5 };
/* DEFAULT: the safe configuration of the backend.  GPU backends: everything in fp32.  CPU: fp32 arithmetic, weights of
 *          HuBERT and RMVPE stored in fp16 (lossless: those checkpoints are fp16).
 * FP32   : everything in fp32 (CPU: fp32 weight storage too).
 * FP16   : faster / smaller, less exact; what becomes fp16 depends on the backend and is reported in
 *          rvcn_stream_info.description:
 *            CPU      fp16 weight storage for all stages (arithmetic stays fp32)
 *            TensorRT Flow + generator, and for models with F0 the convolutional part of RMVPE (rarely flips an F0
 *                     frame between voiced and unvoiced); HuBERT and the TextEncoder stay fp32
 *            Metal    models with F0: HuBERT + synthesizer (RMVPE runs on the CPU in fp32); models without F0:
 *                     Flow + generator only
 *            DirectML not offered by the form in use: runs fp32 */
enum { RVCN_PRECISION_DEFAULT = 0, RVCN_PRECISION_FP32 = 1, RVCN_PRECISION_FP16 = 2 };
enum { RVCN_MIN_SAMPLE_RATE = 8000, RVCN_MAX_SAMPLE_RATE = 192000 };
/* rvcn_stream_config.lite_mode: how the tail held back for the join (crossfade_sec + sola_sec) is used.
 * ORIGINAL: all of it is audio: the crossfade is crossfade_sec long.
 * 1       : the crossfade is 0.01 s; the rest of crossfade_sec is right context for the model only and is never
 *           output.  The delay (latency_sec) is the same as ORIGINAL.  The CPU backend skips the part of the HiFi-GAN
 *           decoder that only that unused audio needs (the audio that is used is bit-identical to computing all of
 *           it); RefineGAN models and GPU backends compute everything and drop it.  With crossfade_sec = 0.01 this
 *           is ORIGINAL.
 * 2       : 1, and on the CPU backend HuBERT is replaced by a causal model (rvcn_stream_config.causal_hubert_path):
 *           its features depend on past audio only, so each chunk computes just the frames the new audio completes
 *           and reuses the earlier ones.  The features are not those of hubert_path: the causal model is distilled
 *           from ContentVec on English and Japanese speech, and follows it less closely than the regular windowed HuBERT does.
 *           Only for voice models trained with ContentVec.  GPU backends have no causal model and run mode 1
 *           (rvcn_stream_info.causal_hubert tells which one runs). */
enum { RVCN_LITE_MODE_ORIGINAL = 0, RVCN_LITE_MODE_1 = 1, RVCN_LITE_MODE_2 = 2 };

typedef struct rvcn_stream rvcn_stream;

/* Settings.  "live": can be changed on a running stream with the setter named; "create": fixed at creation, create a
 * new stream to change it.  Durations are seconds and must be multiples of 0.01 (10 ms); anything else is an error. */
typedef struct rvcn_stream_config {
  uint32_t struct_size;    /* = sizeof(rvcn_stream_config); set by rvcn_stream_config_init */
  int32_t backend;         /* create.  RVCN_BACKEND_* */
  const char* synth_path;  /* create.  RVC v2 .pth (F0 / no F0, 32 / 40 / 48 kHz) */
  const char* hubert_path; /* create.  HuBERT base file (see rvcn_config) */
  const char* rmvpe_path;  /* create.  rmvpe.pt; NULL allowed for models without F0.  CPU backend: or astraf0.pt */
  const char* cache_dir;   /* create.  GPU backends: compiled plans / kernel caches are stored here (NULL: no cache) */
  int32_t in_sample_rate;  /* live (rvcn_stream_set_sample_rates).  Rate of the samples given to process;
                              0 = 16000 (no conversion).  8000..192000. */
  int32_t out_sample_rate; /* live (rvcn_stream_set_sample_rates).  Rate of the samples returned by process;
                              0 = the rate of the model (no conversion).  8000..192000. */
  double chunk_sec;        /* create.  Length of one conversion step; default 0.08.  0.01..2 */
  double context_sec;      /* create.  Audio kept to the left of the chunk as context for the model; default 0.4.  0..10 */
  double crossfade_sec;    /* create.  Crossfade between consecutive chunks; default 0.05.  0.01..0.5, <= chunk_sec.
                              With lite_mode 1 / 2: the length held back for the join; the crossfade itself is 0.01 */
  double sola_sec;         /* create.  Search range for the best join position (SOLA); default 0.01.  0..0.1, 0 = off */
  float pitch_shift;       /* live (rvcn_stream_set_pitch_shift).  Semitones, -48..48; no effect on models without F0 */
  int32_t speaker_id;      /* live on the CPU backend (rvcn_stream_set_speaker_id); create on GPU backends
                              (rvcn_stream_info.speaker_needs_rebuild) */
  /* Feature index ("index" / retrieval of RVC), optional.
   * index_path : create.  faiss IVF Flat file with 768-dimensional vectors (the "added_*.index" of RVC training);
   *              NULL = none.  Other index types are rejected with a clear message.  The file is read without faiss.
   * index_ratio: live (rvcn_stream_set_index).  0..1, how much of the nearest index vectors replaces the HuBERT
   *              feature (official index_rate).  0 = no search at all: the output and the speed are those of a stream
   *              without an index.
   * protect    : live (rvcn_stream_set_index).  0..0.5.  Only with an index and a model with F0: on unvoiced frames
   *              the result is protect * searched + (1 - protect) * original.  0.5 = off, as in the official code.
   * GPU backends: a stream created WITH an index runs HuBERT and the synthesizer as separate graphs with the search
   * on the CPU in between, which is slower than the single graph even while index_ratio is 0.  For the fastest form
   * create the stream without index_path. */
  const char* index_path;
  float index_ratio;
  float protect;           /* rvcn_stream_config_init sets 0.5 */
  int32_t f0_mode;         /* create.  RVCN_F0_ROLLING (default) / RVCN_F0_FULL */
  int32_t precision;       /* create.  RVCN_PRECISION_* */
  int32_t device;          /* create.  GPU index (<0: default device) */
  int32_t threads;         /* create.  CPU threads (CPU backend: all stages; Metal: the RMVPE stage; others: ignored) */
  const int32_t* cpus;     /* create.  optional affinity: logical CPU per thread.  cpus[0] is applied to the thread
                              that calls rvcn_stream_create, cpus[1..] to the pool workers. */
  int32_t n_cpus;
  int32_t spin_us;         /* create.  pool workers busy-wait this long after a job before sleeping (<0: default) */
  uint64_t seed;           /* create.  noise seed (0: default); the same seed and input give the same output on the
                              CPU backend */
  int32_t lite_mode;       /* create.  RVCN_LITE_MODE_* (default ORIGINAL) */
  const char* causal_hubert_path; /* create.  Causal HuBERT file (made by tools/make_causal_hubert.py); required by
                              lite_mode 2 on the CPU backend, which then does not read hubert_path (it must
                              still be given).  Not used otherwise (may be NULL). */
} rvcn_stream_config;

typedef struct rvcn_stream_info {
  int32_t backend;
  int32_t model_sample_rate; /* rate of the voice model: 32000 / 40000 / 48000 (RefineGAN: also 24000) */
  int32_t in_sample_rate;    /* the rates in effect (never 0) */
  int32_t out_sample_rate;
  int32_t has_f0;
  int32_t n_speakers;
  int32_t speaker_needs_rebuild; /* 1: rvcn_stream_set_speaker_id returns RVCN_ERR_UNSUPPORTED; create a new stream */
  int32_t window_samples;    /* 16 kHz samples per inference window (context + chunk + crossfade + sola) */
  int32_t chunk_in_samples;  /* input samples per chunk at in_sample_rate, rounded up (exact when the rate is a
                                multiple of 100): what a real-time caller passes per call for the shortest delay */
  int32_t chunk_out_samples; /* output samples per chunk at out_sample_rate, rounded up */
  double chunk_sec, context_sec, crossfade_sec, sola_sec; /* as configured */
  double latency_sec;        /* crossfade_sec + sola_sec + resample_delay_in_sec + resample_delay_out_sec */
  double resample_delay_in_sec;  /* group delay of the input converter (0 when in_sample_rate is 16000) */
  double resample_delay_out_sec; /* group delay of the output converter (0 when out_sample_rate is the model rate) */
  double build_ms;           /* time spent in rvcn_stream_create */
  char description[192];     /* resolved configuration (precision per stage, graph form, ...) */
  /* feature index; all 0 without an index */
  int32_t index_loaded;
  int32_t index_queries;     /* feature frames searched per chunk (those that reach the output) */
  int64_t index_vectors;
  int64_t index_lists;
  int64_t index_bytes;       /* memory held by the index */
  double index_load_ms;      /* part of build_ms */
  int32_t lite_mode;         /* as configured */
  double join_crossfade_sec; /* length of the crossfade actually applied (crossfade_sec unless lite_mode shortens it) */
  int32_t causal_hubert;     /* 1: the features come from the causal HuBERT (lite_mode 2 on the CPU backend) */
} rvcn_stream_info;

/* Sample counters since creation / the last reset.  Input counters are at in_sample_rate, output counters at
 * out_sample_rate. */
typedef struct rvcn_stream_position {
  int64_t input_samples;    /* input samples accepted */
  int64_t output_samples;   /* output samples written to the caller */
  int64_t chunks;           /* chunks converted */
  int64_t input_end;        /* the output written so far was converted from the input samples [0, input_end): the
                               number of input samples that completed the chunk the last written sample came from
                               (0 before any output; the output is additionally late by latency_sec) */
  int64_t buffered_input;   /* input samples accepted but not yet converted (waiting for the chunk to fill) */
  int64_t pending_output;   /* converted output samples kept in the stream, not yet written to the caller */
} rvcn_stream_position;

RVCN_API void rvcn_stream_config_init(rvcn_stream_config* cfg);
RVCN_API int rvcn_stream_create(const rvcn_stream_config* cfg, rvcn_stream** out);
RVCN_API void rvcn_stream_destroy(rvcn_stream* s);
RVCN_API int rvcn_stream_get_info(const rvcn_stream* s, rvcn_stream_info* info);

/* Converts.  in: n_in samples at in_sample_rate (n_in >= 0; in may be NULL when n_in is 0).
 * out: room for out_capacity samples at out_sample_rate (may be NULL when out_capacity is 0).
 * *n_out (may be NULL): number of samples written to out, 0..out_capacity.
 *   - All n_in samples are always accepted.  They are kept until a chunk (chunk_sec, counted on the 16 kHz side after
 *     the input converter) is complete; every chunk completed by this call is converted before the call returns, so
 *     the call takes (number of chunks completed) x (time of one conversion): 0 chunks -> returns at once.
 *   - Output that does not fit into out stays in the stream (rvcn_stream_position.pending_output) and comes first in
 *     the following calls.  n_in = 0 only fetches pending output.  rvcn_stream_output_bound tells how much room a
 *     call needs to receive everything.
 *   - Real-time use: pass chunk_in_samples per call (or the device's own period: the conversion then runs in the call
 *     that completes the chunk) and give out room for rvcn_stream_output_bound(s, n_in) samples.  In this pattern the
 *     call allocates nothing.
 * On RVCN_ERR_RUNTIME (a backend failure) the chunk being converted is lost; call rvcn_stream_reset before going on. */
RVCN_API int rvcn_stream_process(rvcn_stream* s, const float* in, int32_t n_in, float* out, int32_t out_capacity, int32_t* n_out);
/* End of the input: behaves like rvcn_stream_process with the smallest number of zero samples after which everything
 * that corresponds to the input accepted so far has been converted (the partial chunk is completed, and the tail held
 * back by latency_sec comes out).  The zeros count as input in rvcn_stream_position.  Output is written like in
 * rvcn_stream_process (what does not fit stays pending).  The stream can be used further afterwards. */
RVCN_API int rvcn_stream_flush(rvcn_stream* s, float* out, int32_t out_capacity, int32_t* n_out);
/* Upper bound of the output samples available to a call of rvcn_stream_process with n_in input samples made now
 * (pending output included).  Negative n_in: error code. */
RVCN_API int64_t rvcn_stream_output_bound(const rvcn_stream* s, int64_t n_in);
RVCN_API int rvcn_stream_get_position(const rvcn_stream* s, rvcn_stream_position* pos);
/* Clears everything that depends on past audio: buffered input, pending output, both converters, the window, the F0
 * history, the crossfade tail and the counters (use when the input source changes).  Settings are kept. */
RVCN_API int rvcn_stream_reset(rvcn_stream* s);
/* Changes the input / output rate (0 = default, as in the config) and resets the stream as rvcn_stream_reset does.
 * The model is not rebuilt.  Not for the audio thread: it allocates the filter tables. */
RVCN_API int rvcn_stream_set_sample_rates(rvcn_stream* s, int32_t in_sample_rate, int32_t out_sample_rate);
/* Effective from the next chunk. */
RVCN_API int rvcn_stream_set_pitch_shift(rvcn_stream* s, float semitones);
RVCN_API int rvcn_stream_set_speaker_id(rvcn_stream* s, int32_t speaker_id);
/* index_ratio (0..1) and protect (0..0.5) from the next chunk.  Without an index: accepted, no effect. */
RVCN_API int rvcn_stream_set_index(rvcn_stream* s, float index_ratio, float protect);
/* Times of the last converted chunk (ms): hubert / f0 / synth as reported by the backend (0 for single-graph GPU
 * forms); total_ms = everything the stream did for that chunk (input conversion, model, SOLA, output conversion);
 * calls = chunks converted since creation. */
RVCN_API int rvcn_stream_get_times(const rvcn_stream* s, rvcn_times* t);
/* Time of the index search + mix in the last converted chunk (ms; 0 when it did not run). */
RVCN_API double rvcn_stream_index_ms(const rvcn_stream* s);
/* Time of the two sample-rate converters for the last converted chunk (ms; 0 without conversion). */
RVCN_API double rvcn_stream_resample_ms(const rvcn_stream* s);

/* Noise control: three independent steps around the conversion, all off by default (a stream that never calls
 * rvcn_stream_set_noise converts exactly as before).  Live: every field takes effect with the next chunk.
 *
 *   in -> [resample to 16 kHz] -> [high-pass / low-pass] -> [level] -> [gate] -> model -> [level match] -> ...
 *
 * highpass / lowpass: 4th-order Butterworth filters on the 16 kHz input, before everything else (the model and the
 *   two levels below see the filtered audio).  The band above 8 kHz never reaches the model in any case.
 * gate: the level of a chunk is the largest RMS of its 10 ms pieces.  While it is below gate_db (dBFS), and has been
 *   for about 0.2 s, the chunk is NOT converted: the output is silence and the chunk costs almost no time.  The input
 *   still goes into the window, so the first chunk converted afterwards has the real audio before it as context (the
 *   causal HuBERT of lite mode 2 restarts with the feature of silence before the end of the window).  The join to and
 *   from silence is a fade of the crossfade length.  The delay is unchanged.
 * level_match: the output follows the level of the input: gain = (input RMS / output RMS) ^ (1 - level_match_rate),
 *   measured over 10 ms pieces, smoothed, at most +12 dB.  level_match_rate is the share of the model's own level
 *   (rms_mix_rate of the official RVC): 0 = the level of the input, 1 = no change.  Input that is quiet (noise between
 *   words) comes out as quiet as it went in, instead of at the level the model gives everything. */
typedef struct rvcn_noise_config {
  uint32_t struct_size;   /* = sizeof(rvcn_noise_config); set by rvcn_noise_config_init */
  int32_t highpass;       /* 0 / 1 */
  float highpass_hz;      /* 20..1000; rvcn_noise_config_init sets 100 */
  int32_t lowpass;        /* 0 / 1 */
  float lowpass_hz;       /* 1000..7600; rvcn_noise_config_init sets 7600 */
  int32_t gate;           /* 0 / 1 */
  float gate_db;          /* -100..0 dBFS; rvcn_noise_config_init sets -60 */
  int32_t level_match;    /* 0 / 1 */
  float level_match_rate; /* 0..1; rvcn_noise_config_init sets 0 */
} rvcn_noise_config;
typedef struct rvcn_noise_state {
  int32_t gate_closed;  /* 1: the last chunk was not converted */
  int64_t gated_chunks; /* chunks not converted since creation / the last reset (they count in rvcn_times.calls) */
  float level_db;       /* level of the last chunk as the gate measures it (dBFS, -120 for silence; measured with
                           the gate off as well) */
  float gain_db;        /* gain of level_match at the end of the last chunk (0 when off or not converted) */
} rvcn_noise_state;
RVCN_API void rvcn_noise_config_init(rvcn_noise_config* cfg);
RVCN_API int rvcn_stream_set_noise(rvcn_stream* s, const rvcn_noise_config* cfg);
RVCN_API int rvcn_stream_get_noise_state(const rvcn_stream* s, rvcn_noise_state* st);

/* Checks an index file without loading the vectors (type, dimension, list table against the file size). */
typedef struct rvcn_index_info {
  int64_t vectors;
  int64_t lists;
  int64_t nprobe;
  int64_t memory_bytes; /* what a stream will hold for it */
} rvcn_index_info;
RVCN_API int rvcn_probe_index(const char* index_path, rvcn_index_info* info);

/* Reads the configuration of a voice model without building anything (for model listings / import checks).
 * Fails with the same messages as rvcn_stream_create for unsupported files (v1, an unknown vocoder, unknown layout,
 * not an RVC model). */
/* The feature model (HuBERT base weights) a voice model was trained with.  The network is the same for all of them;
 * the file given as hubert_path must be the one the voice model names.  Files that do not say are ContentVec. */
#define RVCN_EMBEDDER_UNKNOWN (-1) /* a name this library does not know (e.g. Applio's "custom") */
#define RVCN_EMBEDDER_CONTENTVEC 0
#define RVCN_EMBEDDER_CHINESE_HUBERT_BASE 1
#define RVCN_EMBEDDER_JAPANESE_HUBERT_BASE 2
#define RVCN_EMBEDDER_KOREAN_HUBERT_BASE 3
#define RVCN_EMBEDDER_SPIN 4
#define RVCN_EMBEDDER_SPIN_V2 5
/* The decoder of a voice model: the official NSF-HiFiGAN, or Applio's RefineGAN. */
#define RVCN_VOCODER_HIFIGAN 0
#define RVCN_VOCODER_REFINEGAN 1
typedef struct rvcn_model_info {
  int32_t sample_rate; /* 32000 / 40000 / 48000 (RefineGAN: also 24000) */
  int32_t has_f0;
  int32_t n_speakers;
  int32_t embedder; /* RVCN_EMBEDDER_* */
  int32_t vocoder;  /* RVCN_VOCODER_* */
} rvcn_model_info;
RVCN_API int rvcn_probe_model(const char* synth_path, rvcn_model_info* info);

/* Backends.  rvcn_backend_name: "cpu" / "tensorrt" / "directml" / "metal" (NULL for an unknown id).
 * rvcn_backend_status: 1 = usable on this machine, 0 = not (reason is written to `reason`: not part of this build,
 * or the run-time library could not be loaded).  It may load the backend library but creates no device. */
RVCN_API const char* rvcn_backend_name(int32_t backend);
RVCN_API int rvcn_backend_status(int32_t backend, char* reason, size_t reason_size);

#ifdef __cplusplus
}
#endif
#endif /* RVCN_H */
