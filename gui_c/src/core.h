#ifndef LOOPFORGE_CORE_H
#define LOOPFORGE_CORE_H

#include <stddef.h>
#include <stdint.h>

#define LF_MAX_RUNS      32
#define LF_MAX_SHARDS    24
#define LF_MAX_POINTS    512
#define LF_MAX_LOOPS     12
#define LF_MAX_LOGS      200

typedef struct {
    char name[64];
    int vocab_size;
    int d_model;
    int n_heads;
    int n_kv_heads;
    int d_ff;
    int n_prelude;
    int n_core;
    int n_coda;
    int n_loops;
    int max_seq_len;
    int tie_embeddings;
    int qk_norm;
    int peri_ln;
    int use_input_injection;
    int use_loop_embed;
    int grad_checkpointing;
} LFModelConfig;

typedef struct {
    int64_t unique_params;
    int64_t effective_params;
    double unique_params_m;
    double effective_params_m;
    double non_emb_unique_m;
    double non_emb_effective_m;
    int unique_layers;
    int effective_layers;
    int n_loops;
    double gflops_per_tok;
    double est_vram_gb;
    double weight_sharing_ratio;
} LFArchStats;

typedef struct {
    char run_name[64];
    char dataset_train[260];
    char dataset_val[260];
    char dataset_anneal[260];
    double anneal_fraction;
    int use_muon;
    int micro_batch_size;
    int grad_accum_steps;
    int seq_len;
    int max_steps;
    double max_seconds;
    double muon_lr;
    double adam_lr;
    int schedule_wsd;
    int warmup_steps;
    int eval_interval;
    double aux_loop_weight;
} LFTrainConfig;

typedef struct {
    int step;
    double tokens_m;
    double elapsed_s;
    double train_loss;
    double val_loss;     /* < 0 if not evaluated at this point */
    double val_ppl;
    double tok_s;
    double mfu_pct;
    double lr_muon;
    double grad_norm;
    int n_deltas;
    double loop_deltas[LF_MAX_LOOPS];
} LFMetricPoint;

typedef struct {
    int loops;
    int effective_layers;
    double val_loss;
    double val_ppl;
} LFLoopScalePoint;

typedef struct {
    char run_name[64];
    char model_name[64];
    char optimizer[24];
    double unique_params_m;
    double effective_params_m;
    int n_loops;
    int effective_layers;
    double tokens_seen_m;
    double elapsed_s;
    double avg_tok_s;
    double avg_mfu_pct;
    double peak_vram_gb;
    double fineweb_ppl;
    double wikitext_ppl;
    double hellaswag_norm;
    double hellaswag_raw;
    double arc_easy_norm;
    double arc_easy_raw;
    int has_weights;
    int n_val_pts;
    double val_tok_m[LF_MAX_POINTS];
    double val_elapsed_s[LF_MAX_POINTS];
    double val_loss_pts[LF_MAX_POINTS];
    int n_loop_scale;
    LFLoopScalePoint loop_scale[LF_MAX_LOOPS];
} LFRunRecord;

typedef struct {
    char name[96];
    char path[320];
    int64_t tokens;
    double tokens_m;
    double size_mb;
} LFShardInfo;

typedef struct {
    char gpu_name[96];
    int gpu_util_pct;
    double vram_used_gb;
    double vram_total_gb;
    int temp_c;
    double power_w;
    char status[32];      /* idle, running, paused, evaluating */
    char active_run[64];
    int worker_connected;
} LFGpuTelemetry;

/* Preset getters (0 = 330M x3, 1 = 200M x5, 2 = 1B Dense) */
void lf_get_preset(int idx, LFModelConfig *out);
void lf_default_train_config(LFTrainConfig *out);
int lf_estimate_arch(const LFModelConfig *cfg, int batch_size, int seq_len, int use_muon, LFArchStats *out);

/* File & project discovery */
char *lf_read_entire_file(const char *path, size_t *out_len);
int lf_find_project_root(char *out_root, size_t out_sz);
int lf_find_python_exe(const char *project_root, char *out_py, size_t out_sz);

/* Direct native disk scanners (zero network/port required!) */
int lf_scan_runs(const char *project_root, LFRunRecord *out_runs, int max_runs);
int lf_scan_shards(const char *project_root, LFShardInfo *out_shards, int max_shards);

/* JSON command builders for anonymous pipe IPC */
void lf_build_train_cmd(const LFModelConfig *mc, const LFTrainConfig *tc, const char *resume_run, char *out, size_t out_sz);
void lf_build_shootout_cmd(const LFTrainConfig *tc, char *out, size_t out_sz);
void lf_build_generate_cmd(const char *run_name, const char *prompt, int max_tok, double temp, double top_p, double rep_pen, int loop_override, char *out, size_t out_sz);
void lf_build_dataset_cmd(const char *dataset_key, int train_tokens, int val_tokens, char *out, size_t out_sz);
void lf_build_eval_cmd(const char *run_name, char *out, size_t out_sz);

#endif /* LOOPFORGE_CORE_H */
