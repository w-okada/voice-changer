/* rvc-native: C API smoke test (pure C caller, static library). */
#include <stdio.h>
#include <stdlib.h>
#include "rvcn/rvcn.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: rvcn_capi_test synth.pth hubert_base.pt [rmvpe.pt]   (rmvpe.pt: models with F0)\n");
    return 2;
  }
  rvcn_config c;
  rvcn_config_init(&c);
  c.synth_path = argv[1];
  c.hubert_path = argv[2];
  c.rmvpe_path = argc > 3 ? argv[3] : NULL; /* NULL is allowed for models without F0 */
  c.threads = 2;
  rvcn_engine* e = NULL;
  /* failure path: bad file must return an error, not crash */
  rvcn_config bad = c;
  bad.synth_path = "/nonexistent.pth";
  int rc = rvcn_create(&bad, &e);
  printf("bad path -> rc=%d e=%p msg='%s'\n", rc, (void*)e, rvcn_last_error(NULL));
  if (rc == RVCN_OK || e) return 1;
  rc = rvcn_create(&c, &e);
  if (rc != RVCN_OK) {
    fprintf(stderr, "create failed: %s\n", rvcn_last_error(NULL));
    return 1;
  }
  rvcn_info info;
  rvcn_get_info(e, &info);
  printf("sr=%d has_f0=%d samples_per_frame=%d out=%d frames=%d f0_samples=%d speakers=%d arena=%.1f MB\n", info.sample_rate,
         info.has_f0, info.samples_per_frame, info.out_samples, info.frames, info.f0_samples, info.n_speakers,
         (double)info.arena_bytes / 1048576.0);
  if (info.samples_per_frame * 100 != info.sample_rate ||
      info.out_samples != (info.frames - c.skip_head_frames) * info.samples_per_frame) {
    fprintf(stderr, "inconsistent geometry\n");
    return 1;
  }
  float* in = (float*)calloc((size_t)c.block_samples, sizeof(float));
  float* out = (float*)calloc((size_t)info.out_samples, sizeof(float));
  for (int i = 0; i < c.block_samples; ++i) in[i] = 0.1f * (float)((i * 37) % 200 - 100) / 100.0f;
  rc = rvcn_process_block(e, in, out, info.out_samples - 1);
  printf("small buffer -> rc=%d msg='%s'\n", rc, rvcn_last_error(e));
  if (rc == RVCN_OK) return 1;
  if (rvcn_set_speaker(e, 100000) == RVCN_OK) return 1;
  printf("bad speaker -> msg='%s'\n", rvcn_last_error(e));
  rvcn_set_pitch(e, 3.0f);
  for (int k = 0; k < 5; ++k) {
    rc = rvcn_process_block(e, in, out, info.out_samples);
    if (rc != RVCN_OK) return 1;
  }
  rvcn_times t;
  rvcn_get_times(e, &t);
  double s = 0;
  for (int i = 0; i < info.out_samples; ++i) s += (double)out[i] * out[i];
  printf("calls=%llu hubert=%.2f f0=%.2f synth=%.2f total=%.2f ms, out energy=%.6f\n", (unsigned long long)t.calls,
         t.hubert_ms, t.f0_ms, t.synth_ms, t.total_ms, s);
  rvcn_destroy(e);
  free(in);
  free(out);
  printf("OK\n");
  return 0;
}
