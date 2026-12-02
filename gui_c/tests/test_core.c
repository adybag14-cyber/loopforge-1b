#include "../src/core.h"
#include "../src/json_mini.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

int main(void) {
    LFModelConfig c0, c1, c2;
    LFArchStats s0, s1, s2;
    lf_get_preset(0, &c0);
    lf_get_preset(1, &c1);
    lf_get_preset(2, &c2);

    CHECK(lf_estimate_arch(&c0, 4, 1024, 1, &s0) == 1);
    CHECK(lf_estimate_arch(&c1, 4, 1024, 1, &s1) == 1);
    CHECK(lf_estimate_arch(&c2, 8, 1024, 1, &s2) == 1);

    CHECK(s0.unique_params_m > 325.0 && s0.unique_params_m < 335.0);
    CHECK(s0.effective_layers == 30 && s0.n_loops == 3);
    CHECK(s1.unique_params_m > 200.0 && s1.unique_params_m < 208.0);
    CHECK(s1.effective_layers == 25 && s1.n_loops == 5);
    CHECK(s2.unique_params_m > 1000.0 && s2.unique_params_m < 1010.0);
    CHECK(s2.effective_layers == 20 && s2.n_loops == 1);

    printf("Preset 0 (%s): %.2fM uniq / %.2fM eff / %dL / %.2f GB\n", c0.name, s0.unique_params_m, s0.effective_params_m, s0.effective_layers, s0.est_vram_gb);
    printf("Preset 1 (%s): %.2fM uniq / %.2fM eff / %dL / %.2f GB\n", c1.name, s1.unique_params_m, s1.effective_params_m, s1.effective_layers, s1.est_vram_gb);
    printf("Preset 2 (%s): %.2fM uniq / %.2fM eff / %dL / %.2f GB\n", c2.name, s2.unique_params_m, s2.effective_params_m, s2.effective_layers, s2.est_vram_gb);

    const char *sample = "{\"type\":\"metric\",\"step\":42,\"train_loss\":4.1883,\"run_name\":\"champion\"}";
    int step = 0; double loss = 0.0; char rn[32] = {0};
    CHECK(jm_get_int(sample, strlen(sample), "step", &step) && step == 42);
    CHECK(jm_get_double(sample, strlen(sample), "train_loss", &loss) && loss > 4.18 && loss < 4.19);
    CHECK(jm_get_str(sample, strlen(sample), "run_name", rn, sizeof(rn)) && strcmp(rn, "champion") == 0);

    char root[512];
    if (lf_find_project_root(root, sizeof(root))) {
        LFRunRecord runs[LF_MAX_RUNS];
        int nr = lf_scan_runs(root, runs, LF_MAX_RUNS);
        printf("Scanned %d runs in %s\n", nr, root);
        for (int i = 0; i < nr; i++) {
            printf("  - %s: uniq=%.1fM eff=%.1fM FW_PPL=%.2f WT103=%.2f val_pts=%d scale_pts=%d\n",
                runs[i].run_name, runs[i].unique_params_m, runs[i].effective_params_m,
                runs[i].fineweb_ppl, runs[i].wikitext_ppl, runs[i].n_val_pts, runs[i].n_loop_scale);
        }
        CHECK(nr >= 4);
    }

    printf("ALL C CORE UNIT TESTS PASSED!\n");
    return 0;
}
