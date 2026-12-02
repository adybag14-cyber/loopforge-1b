#include "core.h"
#include "json_mini.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <direct.h>
#define lf_getcwd _getcwd
#else
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#define lf_getcwd getcwd
#endif

static int file_exists(const char *path) {
#ifdef _WIN32
    DWORD attr = GetFileAttributesA(path);
    return (attr != INVALID_FILE_ATTRIBUTES) && !(attr & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return (stat(path, &st) == 0) && S_ISREG(st.st_mode);
#endif
}

static int dir_exists(const char *path) {
#ifdef _WIN32
    DWORD attr = GetFileAttributesA(path);
    return (attr != INVALID_FILE_ATTRIBUTES) && (attr & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return (stat(path, &st) == 0) && S_ISDIR(st.st_mode);
#endif
}

static void copy_str(char *dst, size_t sz, const char *src) {
    if (!dst || sz == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= sz) n = sz - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

void lf_get_preset(int idx, LFModelConfig *out) {
    memset(out, 0, sizeof(*out));
    out->vocab_size = 50304;
    out->max_seq_len = 1024;
    out->tie_embeddings = 1;
    out->qk_norm = 1;
    out->peri_ln = 1;

    if (idx == 0) {
        copy_str(out->name, sizeof(out->name), "chrono-330m-x3");
        out->d_model = 1536;
        out->n_heads = 12;
        out->n_kv_heads = 4;
        out->d_ff = 4096;
        out->n_prelude = 0;
        out->n_core = 10;
        out->n_coda = 0;
        out->n_loops = 3;
        out->use_input_injection = 1;
        out->use_loop_embed = 1;
        out->grad_checkpointing = 0;
    } else if (idx == 1) {
        copy_str(out->name, sizeof(out->name), "chrono-200m-x5");
        out->d_model = 1536;
        out->n_heads = 12;
        out->n_kv_heads = 4;
        out->d_ff = 4096;
        out->n_prelude = 0;
        out->n_core = 5;
        out->n_coda = 0;
        out->n_loops = 5;
        out->use_input_injection = 1;
        out->use_loop_embed = 1;
        out->grad_checkpointing = 0;
    } else {
        copy_str(out->name, sizeof(out->name), "dense-1b");
        out->d_model = 2048;
        out->n_heads = 16;
        out->n_kv_heads = 4;
        out->d_ff = 5632;
        out->n_prelude = 0;
        out->n_core = 20;
        out->n_coda = 0;
        out->n_loops = 1;
        out->use_input_injection = 0;
        out->use_loop_embed = 0;
        out->grad_checkpointing = 1;
    }
}

void lf_default_train_config(LFTrainConfig *out) {
    memset(out, 0, sizeof(*out));
    copy_str(out->run_name, sizeof(out->run_name), "native-chrono-200m-x5");
    copy_str(out->dataset_train, sizeof(out->dataset_train), "data/fineweb_edu_train.bin");
    copy_str(out->dataset_val, sizeof(out->dataset_val), "data/fineweb_edu_val.bin");
    copy_str(out->dataset_anneal, sizeof(out->dataset_anneal), "data/fineweb_edu_hq.bin");
    out->anneal_fraction = 0.25;
    out->use_muon = 1;
    out->micro_batch_size = 4;
    out->grad_accum_steps = 8;
    out->seq_len = 1024;
    out->max_steps = 250;
    out->max_seconds = 0.0;
    out->muon_lr = 0.003;
    out->adam_lr = 0.002;
    out->schedule_wsd = 1;
    out->warmup_steps = 25;
    out->eval_interval = 25;
    out->aux_loop_weight = 0.0;
}

int lf_estimate_arch(const LFModelConfig *cfg, int batch_size, int seq_len, int use_muon, LFArchStats *out) {
    if (!cfg || !out) return 0;
    if (cfg->d_model <= 0 || cfg->n_heads <= 0 || cfg->n_kv_heads <= 0 || cfg->n_core <= 0 || cfg->n_loops <= 0) return 0;
    if (cfg->d_model % cfg->n_heads != 0 || cfg->n_heads % cfg->n_kv_heads != 0) return 0;

    int64_t T = (seq_len > 0) ? seq_len : cfg->max_seq_len;
    int64_t d = cfg->d_model;
    int64_t hd = d / cfg->n_heads;
    int64_t kv_d = (int64_t)cfg->n_kv_heads * hd;

    int64_t attn_p = d * (cfg->n_heads * hd) + 2 * d * kv_d + d * d;
    int64_t mlp_p = 3 * d * cfg->d_ff;
    int64_t norm_p = (cfg->peri_ln ? 4 * d : 2 * d) + (cfg->qk_norm ? 2 * hd : 0);
    int64_t layer_p = attn_p + mlp_p + norm_p;

    int64_t emb_p = (int64_t)cfg->vocab_size * d * (cfg->tie_embeddings ? 1 : 2);
    int64_t final_norm_p = 2 * d; /* emb_norm + final_norm */

    int64_t loop_p = 0;
    if (cfg->n_loops > 1) {
        if (cfg->use_loop_embed) {
            loop_p += (int64_t)cfg->n_loops * d;
            loop_p += (int64_t)cfg->n_loops * cfg->n_core * 2;
        }
        if (cfg->use_input_injection) {
            loop_p += (int64_t)cfg->n_loops * d + cfg->n_loops;
        }
    }

    int uniq_l = cfg->n_prelude + cfg->n_core + cfg->n_coda;
    int eff_l = cfg->n_prelude + cfg->n_core * cfg->n_loops + cfg->n_coda;
    int64_t non_emb_u = (int64_t)uniq_l * layer_p;
    int64_t non_emb_e = (int64_t)eff_l * layer_p;
    int64_t uniq_p = emb_p + non_emb_u + final_norm_p + loop_p;
    int64_t eff_p = emb_p + non_emb_e + final_norm_p + loop_p;

    double matmul_flops = 6.0 * (double)(non_emb_e + (int64_t)cfg->vocab_size * d);
    double attn_flops = 12.0 * (double)eff_l * (double)d * (double)T;
    double total_flops = matmul_flops + attn_flops;

    double opt_bytes = use_muon
        ? ((double)non_emb_u * 2.0 + (double)(uniq_p - non_emb_u) * 8.0)
        : ((double)uniq_p * 8.0);
    double weight_bytes = (double)uniq_p * 4.0;
    double grad_bytes = (double)uniq_p * 4.0;
    double act_bytes = cfg->grad_checkpointing
        ? ((double)batch_size * T * d * 2.0 * (eff_l + 4) + 350.0 * 1024.0 * 1024.0)
        : ((double)batch_size * T * d * 2.0 * eff_l * 14.0 + 350.0 * 1024.0 * 1024.0);

    double est_vram = (weight_bytes + grad_bytes + opt_bytes + act_bytes) / (1024.0 * 1024.0 * 1024.0) + 0.9;

    out->unique_params = uniq_p;
    out->effective_params = eff_p;
    out->unique_params_m = (double)uniq_p / 1e6;
    out->effective_params_m = (double)eff_p / 1e6;
    out->non_emb_unique_m = (double)non_emb_u / 1e6;
    out->non_emb_effective_m = (double)non_emb_e / 1e6;
    out->unique_layers = uniq_l;
    out->effective_layers = eff_l;
    out->n_loops = cfg->n_loops;
    out->gflops_per_tok = total_flops / 1e9;
    out->est_vram_gb = est_vram;
    out->weight_sharing_ratio = (uniq_p > 0) ? ((double)eff_p / (double)uniq_p) : 1.0;
    return 1;
}

char *lf_read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    buf[n] = '\0';
    fclose(f);
    if (out_len) *out_len = n;
    return buf;
}

static int check_root_candidate(const char *dir) {
    char probe[1024];
    snprintf(probe, sizeof(probe), "%s/loopforge/worker.py", dir);
    return file_exists(probe);
}

int lf_find_project_root(char *out_root, size_t out_sz) {
    const char *env_root = getenv("LOOPFORGE_ROOT");
    if (env_root && check_root_candidate(env_root)) {
        copy_str(out_root, out_sz, env_root);
        return 1;
    }

    char starts[2][512];
    int n_starts = 0;
    if (lf_getcwd(starts[n_starts], sizeof(starts[0]))) n_starts++;

#ifdef _WIN32
    char exe[512];
    if (GetModuleFileNameA(NULL, exe, sizeof(exe)) > 0) {
        char *slash = strrchr(exe, '\\');
        if (slash) *slash = '\0';
        copy_str(starts[n_starts++], sizeof(starts[0]), exe);
    }
#else
    char exe[512];
    ssize_t rl = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (rl > 0) {
        exe[rl] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash) *slash = '\0';
        copy_str(starts[n_starts++], sizeof(starts[0]), exe);
    }
#endif

    for (int s = 0; s < n_starts; s++) {
        char cur[512];
        copy_str(cur, sizeof(cur), starts[s]);
        for (int up = 0; up < 5; up++) {
            if (check_root_candidate(cur)) {
                copy_str(out_root, out_sz, cur);
                return 1;
            }
            char *sl1 = strrchr(cur, '\\');
            char *sl2 = strrchr(cur, '/');
            char *sl = (sl1 > sl2) ? sl1 : sl2;
            if (!sl || sl == cur) break;
            *sl = '\0';
        }
    }

    if (n_starts > 0) copy_str(out_root, out_sz, starts[0]);
    else copy_str(out_root, out_sz, ".");
    return 0;
}

int lf_find_python_exe(const char *project_root, char *out_py, size_t out_sz) {
    const char *env_py = getenv("LOOPFORGE_PYTHON");
    if (env_py && file_exists(env_py)) {
        copy_str(out_py, out_sz, env_py);
        return 1;
    }
    char cand[512];
#ifdef _WIN32
    const char *rels[] = {
        ".gpu-venv\\Scripts\\python.exe",
        ".venv\\Scripts\\python.exe",
        "venv\\Scripts\\python.exe"
    };
    for (int i = 0; i < 3; i++) {
        snprintf(cand, sizeof(cand), "%s\\%s", project_root, rels[i]);
        if (file_exists(cand)) { copy_str(out_py, out_sz, cand); return 1; }
    }
    const char *up = getenv("USERPROFILE");
    if (up) {
        snprintf(cand, sizeof(cand), "%s\\inkling-kernel-agent\\.gpu-venv\\Scripts\\python.exe", up);
        if (file_exists(cand)) { copy_str(out_py, out_sz, cand); return 1; }
    }
    copy_str(out_py, out_sz, "python.exe");
#else
    const char *rels[] = { ".gpu-venv/bin/python", ".venv/bin/python", "venv/bin/python" };
    for (int i = 0; i < 3; i++) {
        snprintf(cand, sizeof(cand), "%s/%s", project_root, rels[i]);
        if (file_exists(cand)) { copy_str(out_py, out_sz, cand); return 1; }
    }
    copy_str(out_py, out_sz, "python3");
#endif
    return 0;
}

static void parse_run_dir(const char *run_dir, const char *run_name, LFRunRecord *rec) {
    memset(rec, 0, sizeof(*rec));
    copy_str(rec->run_name, sizeof(rec->run_name), run_name);
    copy_str(rec->optimizer, sizeof(rec->optimizer), "muon");

    char p[1024];
    snprintf(p, sizeof(p), "%s/best.safetensors", run_dir);
    rec->has_weights = file_exists(p);
    if (!rec->has_weights) {
        snprintf(p, sizeof(p), "%s/model.safetensors", run_dir);
        rec->has_weights = file_exists(p);
    }

    /* 1. config.json */
    snprintf(p, sizeof(p), "%s/config.json", run_dir);
    size_t clen = 0;
    char *ctxt = lf_read_entire_file(p, &clen);
    if (ctxt) {
        size_t mlen = 0, plen = 0;
        const char *mobj = jm_get_obj(ctxt, clen, "model_config", &mlen);
        if (mobj) {
            jm_get_str(mobj, mlen, "name", rec->model_name, sizeof(rec->model_name));
            jm_get_int(mobj, mlen, "n_loops", &rec->n_loops);
        }
        const char *pobj = jm_get_obj(ctxt, clen, "param_stats", &plen);
        if (pobj) {
            jm_get_double(pobj, plen, "unique_params_m", &rec->unique_params_m);
            jm_get_double(pobj, plen, "effective_params_m", &rec->effective_params_m);
            jm_get_int(pobj, plen, "effective_layers", &rec->effective_layers);
            if (rec->n_loops <= 0) jm_get_int(pobj, plen, "n_loops", &rec->n_loops);
        }
        free(ctxt);
    }

    /* 2. metrics.json */
    snprintf(p, sizeof(p), "%s/metrics.json", run_dir);
    size_t mlen = 0;
    char *mtxt = lf_read_entire_file(p, &mlen);
    if (mtxt) {
        size_t slen = 0, hlen = 0;
        const char *sobj = jm_get_obj(mtxt, mlen, "summary", &slen);
        if (sobj) {
            jm_get_double(sobj, slen, "tokens_seen_m", &rec->tokens_seen_m);
            jm_get_double(sobj, slen, "elapsed_s", &rec->elapsed_s);
            jm_get_double(sobj, slen, "avg_tok_s", &rec->avg_tok_s);
            jm_get_double(sobj, slen, "avg_mfu_pct", &rec->avg_mfu_pct);
            jm_get_double(sobj, slen, "peak_vram_gb", &rec->peak_vram_gb);
            jm_get_double(sobj, slen, "best_val_ppl", &rec->fineweb_ppl);
            jm_get_str(sobj, slen, "optimizer", rec->optimizer, sizeof(rec->optimizer));
        }
        const char *harr = jm_get_arr(mtxt, mlen, "history", &hlen);
        if (harr) {
            const char *cur = harr + 1;
            const char *end = harr + hlen;
            while (cur < end && rec->n_val_pts < LF_MAX_POINTS) {
                while (cur < end && *cur != '{') cur++;
                if (cur >= end) break;
                size_t el = jm_span_len(cur, end);
                if (!el) break;
                int step = 0;
                double vl = 0.0, tm = 0.0, es = 0.0;
                if (jm_get_int(cur, el, "step", &step) && step > 0 && jm_get_double(cur, el, "val_loss", &vl)) {
                    jm_get_double(cur, el, "tokens_m", &tm);
                    jm_get_double(cur, el, "elapsed_s", &es);
                    int idx = rec->n_val_pts++;
                    rec->val_tok_m[idx] = tm;
                    rec->val_elapsed_s[idx] = es;
                    rec->val_loss_pts[idx] = vl;
                }
                cur += el;
            }
        }
        free(mtxt);
    }

    /* 3. eval_results.json */
    snprintf(p, sizeof(p), "%s/eval_results.json", run_dir);
    size_t elen = 0;
    char *etxt = lf_read_entire_file(p, &elen);
    if (etxt) {
        size_t sub = 0;
        const char *fw = jm_get_obj(etxt, elen, "fineweb_edu_val", &sub);
        if (fw) jm_get_double(fw, sub, "ppl", &rec->fineweb_ppl);
        const char *wt = jm_get_obj(etxt, elen, "wikitext103_test", &sub);
        if (wt) jm_get_double(wt, sub, "ppl", &rec->wikitext_ppl);
        const char *hs = jm_get_obj(etxt, elen, "hellaswag_200", &sub);
        if (hs) {
            jm_get_double(hs, sub, "acc_norm_pct", &rec->hellaswag_norm);
            jm_get_double(hs, sub, "acc_raw_pct", &rec->hellaswag_raw);
        }
        const char *arc = jm_get_obj(etxt, elen, "arc_easy_200", &sub);
        if (arc) {
            jm_get_double(arc, sub, "acc_norm_pct", &rec->arc_easy_norm);
            jm_get_double(arc, sub, "acc_raw_pct", &rec->arc_easy_raw);
        }
        const char *ls = jm_get_arr(etxt, elen, "test_time_loop_scaling", &sub);
        if (ls) {
            const char *cur = ls + 1;
            const char *end = ls + sub;
            while (cur < end && rec->n_loop_scale < LF_MAX_LOOPS) {
                while (cur < end && *cur != '{') cur++;
                if (cur >= end) break;
                size_t sp = jm_span_len(cur, end);
                if (!sp) break;
                LFLoopScalePoint *pt = &rec->loop_scale[rec->n_loop_scale++];
                memset(pt, 0, sizeof(*pt));
                jm_get_int(cur, sp, "loops", &pt->loops);
                jm_get_int(cur, sp, "effective_layers", &pt->effective_layers);
                jm_get_double(cur, sp, "val_loss", &pt->val_loss);
                jm_get_double(cur, sp, "val_ppl", &pt->val_ppl);
                cur += sp;
            }
        }
        free(etxt);
    }
}

int lf_scan_runs(const char *project_root, LFRunRecord *out_runs, int max_runs) {
    char runs_root[512];
    snprintf(runs_root, sizeof(runs_root), "%s/runs", project_root);
    if (!dir_exists(runs_root)) return 0;

    int count = 0;
#ifdef _WIN32
    char pattern[540];
    snprintf(pattern, sizeof(pattern), "%s\\*", runs_root);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        if (fd.cFileName[0] == '.') continue;
        char full[896], cfg[960];
        snprintf(full, sizeof(full), "%s/%s", runs_root, fd.cFileName);
        snprintf(cfg, sizeof(cfg), "%s/config.json", full);
        if (!file_exists(cfg)) continue;
        if (count < max_runs) {
            parse_run_dir(full, fd.cFileName, &out_runs[count++]);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(runs_root);
    if (!d) return 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && count < max_runs) {
        if (ent->d_name[0] == '.') continue;
        char full[540], cfg[560];
        snprintf(full, sizeof(full), "%s/%s", runs_root, ent->d_name);
        snprintf(cfg, sizeof(cfg), "%s/config.json", full);
        if (dir_exists(full) && file_exists(cfg)) {
            parse_run_dir(full, ent->d_name, &out_runs[count++]);
        }
    }
    closedir(d);
#endif
    return count;
}

int lf_scan_shards(const char *project_root, LFShardInfo *out_shards, int max_shards) {
    char data_root[512];
    snprintf(data_root, sizeof(data_root), "%s/data", project_root);
    if (!dir_exists(data_root)) return 0;

    int count = 0;
#ifdef _WIN32
    char pattern[540];
    snprintf(pattern, sizeof(pattern), "%s\\*.bin", data_root);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        if (count < max_shards) {
            LFShardInfo *s = &out_shards[count++];
            memset(s, 0, sizeof(*s));
            copy_str(s->name, sizeof(s->name), fd.cFileName);
            snprintf(s->path, sizeof(s->path), "data/%s", fd.cFileName);
            uint64_t sz = ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;
            s->tokens = (int64_t)(sz / 2);
            s->tokens_m = (double)s->tokens / 1e6;
            s->size_mb = (double)sz / 1e6;
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(data_root);
    if (!d) return 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && count < max_shards) {
        size_t nl = strlen(ent->d_name);
        if (nl < 5 || strcmp(ent->d_name + nl - 4, ".bin") != 0) continue;
        char full[540];
        snprintf(full, sizeof(full), "%s/%s", data_root, ent->d_name);
        struct stat st;
        if (stat(full, &st) == 0 && S_ISREG(st.st_mode)) {
            LFShardInfo *s = &out_shards[count++];
            memset(s, 0, sizeof(*s));
            copy_str(s->name, sizeof(s->name), ent->d_name);
            snprintf(s->path, sizeof(s->path), "data/%s", ent->d_name);
            s->tokens = (int64_t)(st.st_size / 2);
            s->tokens_m = (double)s->tokens / 1e6;
            s->size_mb = (double)st.st_size / 1e6;
        }
    }
    closedir(d);
#endif
    return count;
}

void lf_build_train_cmd(const LFModelConfig *mc, const LFTrainConfig *tc, const char *resume_run, char *out, size_t out_sz) {
    char mname[128], rname[128], dtr[520], dva[520], dan[520], res[128];
    jm_escape_str(mc->name, mname, sizeof(mname));
    jm_escape_str(tc->run_name, rname, sizeof(rname));
    jm_escape_str(tc->dataset_train, dtr, sizeof(dtr));
    jm_escape_str(tc->dataset_val, dva, sizeof(dva));
    jm_escape_str(tc->dataset_anneal, dan, sizeof(dan));
    jm_escape_str(resume_run ? resume_run : "", res, sizeof(res));

    snprintf(out, out_sz,
        "{\"cmd\":\"start_train\",\"resume_from\":\"%s\","
        "\"model_config\":{\"name\":\"%s\",\"vocab_size\":%d,\"d_model\":%d,\"n_heads\":%d,\"n_kv_heads\":%d,"
        "\"d_ff\":%d,\"n_prelude\":%d,\"n_core\":%d,\"n_coda\":%d,\"n_loops\":%d,\"max_seq_len\":%d,"
        "\"tie_embeddings\":%s,\"qk_norm\":%s,\"peri_ln\":%s,\"use_input_injection\":%s,\"use_loop_embed\":%s,\"grad_checkpointing\":%s},"
        "\"train_config\":{\"run_name\":\"%s\",\"dataset_train\":\"%s\",\"dataset_val\":\"%s\",\"dataset_anneal\":\"%s\","
        "\"anneal_fraction\":%.3f,\"optimizer\":\"%s\",\"micro_batch_size\":%d,\"grad_accum_steps\":%d,\"seq_len\":%d,"
        "\"max_steps\":%d,\"max_seconds\":%.1f,\"muon_lr\":%.6f,\"adam_lr\":%.6f,\"schedule\":\"%s\","
        "\"warmup_steps\":%d,\"eval_interval\":%d,\"aux_loop_loss_weight\":%.3f}}",
        res, mname, mc->vocab_size, mc->d_model, mc->n_heads, mc->n_kv_heads,
        mc->d_ff, mc->n_prelude, mc->n_core, mc->n_coda, mc->n_loops, mc->max_seq_len,
        mc->tie_embeddings ? "true" : "false", mc->qk_norm ? "true" : "false", mc->peri_ln ? "true" : "false",
        mc->use_input_injection ? "true" : "false", mc->use_loop_embed ? "true" : "false", mc->grad_checkpointing ? "true" : "false",
        rname, dtr, dva, dan, tc->anneal_fraction, tc->use_muon ? "muon" : "adamw",
        tc->micro_batch_size, tc->grad_accum_steps, tc->seq_len, tc->max_steps, tc->max_seconds,
        tc->muon_lr, tc->adam_lr, tc->schedule_wsd ? "wsd" : "cosine", tc->warmup_steps, tc->eval_interval, tc->aux_loop_weight);
}

void lf_build_shootout_cmd(const LFTrainConfig *tc, char *out, size_t out_sz) {
    char dtr[520], dva[520];
    jm_escape_str(tc->dataset_train, dtr, sizeof(dtr));
    jm_escape_str(tc->dataset_val, dva, sizeof(dva));
    snprintf(out, out_sz,
        "{\"cmd\":\"start_shootout\",\"max_steps\":%d,\"max_seconds_per_model\":480.0,\"optimizer\":\"%s\",\"dataset_train\":\"%s\",\"dataset_val\":\"%s\"}",
        tc->max_steps, tc->use_muon ? "muon" : "adamw", dtr, dva);
}

void lf_build_generate_cmd(const char *run_name, const char *prompt, int max_tok, double temp, double top_p, double rep_pen, int loop_override, char *out, size_t out_sz) {
    char rn[128], pr[4096];
    jm_escape_str(run_name, rn, sizeof(rn));
    jm_escape_str(prompt, pr, sizeof(pr));
    snprintf(out, out_sz,
        "{\"cmd\":\"generate\",\"run_name\":\"%s\",\"prompt\":\"%s\",\"max_new_tokens\":%d,\"temperature\":%.3f,\"top_p\":%.3f,\"repetition_penalty\":%.3f,\"n_loops_override\":%d}",
        rn, pr, max_tok, temp, top_p, rep_pen, loop_override);
}

void lf_build_dataset_cmd(const char *dataset_key, int train_tokens, int val_tokens, char *out, size_t out_sz) {
    char dk[64];
    jm_escape_str(dataset_key, dk, sizeof(dk));
    snprintf(out, out_sz, "{\"cmd\":\"prepare_dataset\",\"dataset_key\":\"%s\",\"train_tokens\":%d,\"val_tokens\":%d}", dk, train_tokens, val_tokens);
}

void lf_build_eval_cmd(const char *run_name, char *out, size_t out_sz) {
    char rn[128];
    jm_escape_str(run_name, rn, sizeof(rn));
    snprintf(out, out_sz, "{\"cmd\":\"eval_run\",\"run_name\":\"%s\"}", rn);
}
