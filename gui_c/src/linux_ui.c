/*
 * LoopForge-1B Native Linux Desktop Studio (Pure C99 GTK3 + Cairo — Zero Ports, Zero Browser)
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L

#include <gtk/gtk.h>
#include <cairo.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core.h"
#include "ipc.h"
#include "json_mini.h"

typedef struct {
    char project_root[512];
    char python_exe[512];
    LFIpcClient *ipc;

    LFModelConfig mcfg;
    LFArchStats mstats;
    LFTrainConfig tcfg;
    LFGpuTelemetry gpu;
    LFRunRecord runs[LF_MAX_RUNS];
    int n_runs;
    LFShardInfo shards[LF_MAX_SHARDS];
    int n_shards;

    GtkWidget *lbl_gpu;
    GtkWidget *lbl_arch_stats;
    GtkWidget *vram_bar;
    GtkWidget *arch_canvas;
    GtkWidget *arena_list;
    GtkWidget *txt_log;
    GtkWidget *txt_prompt;
    GtkWidget *txt_output;
    GtkWidget *lbl_gen_stats;
    GtkWidget *combo_runs;
    GtkWidget *spin_loops;
    GtkWidget *ent_run_name;
    GtkWidget *ent_steps;
} LinuxApp;

static LinuxApp L;

static void append_log_gtk(const char *line) {
    if (!L.txt_log || !line) return;
    GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(L.txt_log));
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(buf, &end);
    gtk_text_buffer_insert(buf, &end, line, -1);
    gtk_text_buffer_insert(buf, &end, "\n", 1);
}

static void refresh_arch_ui(void) {
    lf_estimate_arch(&L.mcfg, L.tcfg.micro_batch_size, L.mcfg.max_seq_len, L.tcfg.use_muon, &L.mstats);
    char buf[256];
    snprintf(buf, sizeof(buf),
        "<b>%s</b>   |   Unique: <b>%.2fM</b>   |   Effective: <b>%.2fM</b> (%dL, %dx loops)   |   %.2f GFLOP/tok   |   Est VRAM: <b>%.2f GB / 24 GB</b>",
        L.mcfg.name, L.mstats.unique_params_m, L.mstats.effective_params_m,
        L.mstats.effective_layers, L.mcfg.n_loops, L.mstats.gflops_per_tok, L.mstats.est_vram_gb);
    gtk_label_set_markup(GTK_LABEL(L.lbl_arch_stats), buf);
    double f = L.mstats.est_vram_gb / 24.0;
    if (f > 1.0) f = 1.0;
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(L.vram_bar), f);
    if (L.arch_canvas) gtk_widget_queue_draw(L.arch_canvas);
}

static gboolean draw_topology_cb(GtkWidget *w, cairo_t *cr, gpointer data) {
    (void)data;
    int W = gtk_widget_get_allocated_width(w);
    int H = gtk_widget_get_allocated_height(w);
    cairo_set_source_rgb(cr, 0.04, 0.06, 0.10);
    cairo_rectangle(cr, 0, 0, W, H);
    cairo_fill(cr);

    int midy = H / 2;
    cairo_set_source_rgb(cr, 0.22, 0.74, 0.97);
    cairo_set_line_width(cr, 2.0);
    cairo_rectangle(cr, 24, midy - 36, 130, 72);
    cairo_stroke(cr);

    int cx = 190, cw = W - 380;
    if (cw < 240) cw = 240;
    cairo_rectangle(cr, cx, midy - 64, cw, 128);
    cairo_stroke(cr);

    cairo_rectangle(cr, cx + cw + 36, midy - 36, 130, 72);
    cairo_stroke(cr);

    cairo_set_source_rgb(cr, 0.90, 0.93, 0.98);
    cairo_select_font_face(cr, "Sans", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_BOLD);
    cairo_set_font_size(cr, 13.0);
    cairo_move_to(cr, 36, midy + 4);
    cairo_show_text(cr, "Token Embed");

    char lbl[96];
    snprintf(lbl, sizeof(lbl), "ChronoLoop Core: %d blocks x %d loops (%dL) | GQA+RoPE+QK-Norm+SwiGLU",
        L.mcfg.n_core, L.mcfg.n_loops, L.mstats.effective_layers);
    cairo_move_to(cr, cx + 16, midy + 4);
    cairo_show_text(cr, lbl);

    cairo_move_to(cr, cx + cw + 46, midy + 4);
    cairo_show_text(cr, "RMSNorm+Head");
    return FALSE;
}

static void refresh_runs_gtk(void) {
    L.n_runs = lf_scan_runs(L.project_root, L.runs, LF_MAX_RUNS);
    L.n_shards = lf_scan_shards(L.project_root, L.shards, LF_MAX_SHARDS);

    GtkListStore *store = GTK_LIST_STORE(gtk_tree_view_get_model(GTK_TREE_VIEW(L.arena_list)));
    gtk_list_store_clear(store);
    gtk_combo_box_text_remove_all(GTK_COMBO_BOX_TEXT(L.combo_runs));

    for (int i = 0; i < L.n_runs; i++) {
        LFRunRecord *r = &L.runs[i];
        GtkTreeIter it;
        char uniq[32], eff[32], loops[32], tok[32], ppl[32], wt[32], hs[32];
        snprintf(uniq, sizeof(uniq), "%.1fM", r->unique_params_m);
        snprintf(eff, sizeof(eff), "%.1fM", r->effective_params_m);
        snprintf(loops, sizeof(loops), "x%d / %dL", r->n_loops, r->effective_layers);
        snprintf(tok, sizeof(tok), "%.2fM", r->tokens_seen_m);
        snprintf(ppl, sizeof(ppl), "%.2f", r->fineweb_ppl);
        snprintf(wt, sizeof(wt), "%.1f", r->wikitext_ppl);
        snprintf(hs, sizeof(hs), "%.1f%% / %.1f%%", r->hellaswag_norm, r->arc_easy_raw);
        gtk_list_store_append(store, &it);
        gtk_list_store_set(store, &it, 0, r->run_name, 1, uniq, 2, eff, 3, loops, 4, tok, 5, ppl, 6, wt, 7, hs, -1);
        if (r->has_weights) gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(L.combo_runs), r->run_name);
    }
    gtk_combo_box_set_active(GTK_COMBO_BOX(L.combo_runs), 0);
}

static gboolean handle_ipc_idle(gpointer data) {
    char *json = (char *)data;
    size_t len = strlen(json);
    char typ[48] = {0};
    if (jm_get_str(json, len, "type", typ, sizeof(typ))) {
        if (strcmp(typ, "telemetry") == 0) {
            jm_get_str(json, len, "gpu_name", L.gpu.gpu_name, sizeof(L.gpu.gpu_name));
            jm_get_int(json, len, "gpu_util_pct", &L.gpu.gpu_util_pct);
            jm_get_double(json, len, "vram_used_gb", &L.gpu.vram_used_gb);
            jm_get_double(json, len, "vram_total_gb", &L.gpu.vram_total_gb);
            jm_get_str(json, len, "status", L.gpu.status, sizeof(L.gpu.status));
            char t[256];
            snprintf(t, sizeof(t), "[%s]  %s (%d%%)  |  VRAM %.1f/%.1f GB  |  Zero TCP Ports",
                L.gpu.status[0] ? L.gpu.status : "IDLE", L.gpu.gpu_name, L.gpu.gpu_util_pct, L.gpu.vram_used_gb, L.gpu.vram_total_gb);
            gtk_label_set_text(GTK_LABEL(L.lbl_gpu), t);
        } else if (strcmp(typ, "log") == 0) {
            char line[512] = {0};
            if (jm_get_str(json, len, "line", line, sizeof(line))) append_log_gtk(line);
        } else if (strcmp(typ, "gen_done") == 0) {
            char full[8192] = {0};
            jm_get_str(json, len, "full_text", full, sizeof(full));
            GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(L.txt_output));
            gtk_text_buffer_set_text(buf, full, -1);
            double dtps = 0.0; int aloops = 1;
            jm_get_double(json, len, "decode_tok_s", &dtps);
            jm_get_int(json, len, "active_loops", &aloops);
            char st[128]; snprintf(st, sizeof(st), "Done | %.1f tok/s | active loops: %dx", dtps, aloops);
            gtk_label_set_text(GTK_LABEL(L.lbl_gen_stats), st);
        } else if (strcmp(typ, "done") == 0 || strcmp(typ, "eval_done") == 0) {
            refresh_runs_gtk();
        }
    }
    free(json);
    return G_SOURCE_REMOVE;
}

static void ipc_cb(const char *line, void *ud) {
    (void)ud;
    g_idle_add(handle_ipc_idle, strdup(line));
}

static void on_preset_clicked(GtkButton *btn, gpointer idx_ptr) {
    (void)btn;
    lf_get_preset((int)(intptr_t)idx_ptr, &L.mcfg);
    refresh_arch_ui();
}

static void on_start_train(GtkButton *btn, gpointer ud) {
    (void)btn; (void)ud;
    snprintf(L.tcfg.run_name, sizeof(L.tcfg.run_name), "%s", gtk_entry_get_text(GTK_ENTRY(L.ent_run_name)));
    L.tcfg.max_steps = atoi(gtk_entry_get_text(GTK_ENTRY(L.ent_steps)));
    char cmd[4096];
    lf_build_train_cmd(&L.mcfg, &L.tcfg, "", cmd, sizeof(cmd));
    lf_ipc_send(L.ipc, cmd);
}

static void on_stop_train(GtkButton *btn, gpointer ud) {
    (void)btn; (void)ud;
    lf_ipc_send(L.ipc, "{\"cmd\":\"stop_train\"}");
}

static void on_generate(GtkButton *btn, gpointer ud) {
    (void)btn; (void)ud;
    gchar *rn = gtk_combo_box_text_get_active_text(GTK_COMBO_BOX_TEXT(L.combo_runs));
    if (!rn) return;
    GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(L.txt_prompt));
    GtkTextIter s, e; gtk_text_buffer_get_bounds(buf, &s, &e);
    gchar *pr = gtk_text_buffer_get_text(buf, &s, &e, FALSE);
    int k = gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(L.spin_loops));
    char cmd[6144];
    lf_build_generate_cmd(rn, pr, 140, 0.7, 0.9, 1.1, k, cmd, sizeof(cmd));
    gtk_label_set_text(GTK_LABEL(L.lbl_gen_stats), "Generating over zero-port pipe...");
    lf_ipc_send(L.ipc, cmd);
    g_free(pr); g_free(rn);
}

int main(int argc, char **argv) {
    gtk_init(&argc, &argv);
    g_object_set(gtk_settings_get_default(), "gtk-application-prefer-dark-theme", TRUE, NULL);

    lf_find_project_root(L.project_root, sizeof(L.project_root));
    lf_find_python_exe(L.project_root, L.python_exe, sizeof(L.python_exe));
    lf_get_preset(0, &L.mcfg);
    lf_default_train_config(&L.tcfg);

    GtkWidget *win = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(win), "LoopForge-1B Native C Studio (Zero Ports)");
    gtk_window_set_default_size(GTK_WINDOW(win), 1240, 800);
    g_signal_connect(win, "destroy", G_CALLBACK(gtk_main_quit), NULL);

    GtkWidget *root = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(root), 10);
    gtk_container_add(GTK_CONTAINER(win), root);

    L.lbl_gpu = gtk_label_new("[IDLE] Native C GTK3 Studio | Zero TCP Ports");
    gtk_box_pack_start(GTK_BOX(root), L.lbl_gpu, FALSE, FALSE, 4);

    GtkWidget *nb = gtk_notebook_new();
    gtk_box_pack_start(GTK_BOX(root), nb, TRUE, TRUE, 0);

    /* Tab 1: Architecture */
    GtkWidget *t1 = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(t1), 12);
    GtkWidget *prow = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    const char *pl[3] = { "ChronoLoop 330M x 3", "ChronoLoop 200M x 5 (Best 1B)", "Dense 1B (No Loop)" };
    for (int i = 0; i < 3; i++) {
        GtkWidget *b = gtk_button_new_with_label(pl[i]);
        g_signal_connect(b, "clicked", G_CALLBACK(on_preset_clicked), (gpointer)(intptr_t)i);
        gtk_box_pack_start(GTK_BOX(prow), b, TRUE, TRUE, 0);
    }
    gtk_box_pack_start(GTK_BOX(t1), prow, FALSE, FALSE, 0);
    L.lbl_arch_stats = gtk_label_new("");
    gtk_box_pack_start(GTK_BOX(t1), L.lbl_arch_stats, FALSE, FALSE, 6);
    L.vram_bar = gtk_progress_bar_new();
    gtk_box_pack_start(GTK_BOX(t1), L.vram_bar, FALSE, FALSE, 4);
    L.arch_canvas = gtk_drawing_area_new();
    g_signal_connect(L.arch_canvas, "draw", G_CALLBACK(draw_topology_cb), NULL);
    gtk_box_pack_start(GTK_BOX(t1), L.arch_canvas, TRUE, TRUE, 4);
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), t1, gtk_label_new("1. Architecture"));

    /* Tab 2: Trainer */
    GtkWidget *t2 = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(t2), 12);
    GtkWidget *ctrl = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    L.ent_run_name = gtk_entry_new(); gtk_entry_set_text(GTK_ENTRY(L.ent_run_name), L.tcfg.run_name);
    L.ent_steps = gtk_entry_new(); gtk_entry_set_text(GTK_ENTRY(L.ent_steps), "250");
    GtkWidget *bstart = gtk_button_new_with_label("Launch Training");
    GtkWidget *bstop  = gtk_button_new_with_label("Stop & Save");
    g_signal_connect(bstart, "clicked", G_CALLBACK(on_start_train), NULL);
    g_signal_connect(bstop, "clicked", G_CALLBACK(on_stop_train), NULL);
    gtk_box_pack_start(GTK_BOX(ctrl), L.ent_run_name, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(ctrl), L.ent_steps, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(ctrl), bstart, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(ctrl), bstop, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(t2), ctrl, FALSE, FALSE, 0);
    L.txt_log = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(L.txt_log), FALSE);
    GtkWidget *sc = gtk_scrolled_window_new(NULL, NULL);
    gtk_container_add(GTK_CONTAINER(sc), L.txt_log);
    gtk_box_pack_start(GTK_BOX(t2), sc, TRUE, TRUE, 0);
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), t2, gtk_label_new("2. Trainer"));

    /* Tab 3: Arena */
    GtkListStore *store = gtk_list_store_new(8, G_TYPE_STRING, G_TYPE_STRING, G_TYPE_STRING, G_TYPE_STRING, G_TYPE_STRING, G_TYPE_STRING, G_TYPE_STRING, G_TYPE_STRING);
    L.arena_list = gtk_tree_view_new_with_model(GTK_TREE_MODEL(store));
    const char *cols[8] = { "Run", "Unique", "Effective", "Loops/Depth", "Tokens", "FineWeb PPL", "WT103 PPL", "HS / ARC" };
    for (int i = 0; i < 8; i++) {
        GtkCellRenderer *r = gtk_cell_renderer_text_new();
        GtkTreeViewColumn *c = gtk_tree_view_column_new_with_attributes(cols[i], r, "text", i, NULL);
        gtk_tree_view_append_column(GTK_TREE_VIEW(L.arena_list), c);
    }
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), L.arena_list, gtk_label_new("3. 1B Arena"));

    /* Tab 4: Playground */
    GtkWidget *t4 = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(t4), 12);
    GtkWidget *prow4 = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    L.combo_runs = gtk_combo_box_text_new();
    L.spin_loops = gtk_spin_button_new_with_range(0, 8, 1);
    GtkWidget *bgen = gtk_button_new_with_label("Generate on GPU");
    g_signal_connect(bgen, "clicked", G_CALLBACK(on_generate), NULL);
    L.lbl_gen_stats = gtk_label_new("Ready (0 = Auto trained K)");
    gtk_box_pack_start(GTK_BOX(prow4), L.combo_runs, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(prow4), L.spin_loops, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(prow4), bgen, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(prow4), L.lbl_gen_stats, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(t4), prow4, FALSE, FALSE, 0);

    L.txt_prompt = gtk_text_view_new();
    gtk_text_buffer_set_text(gtk_text_view_get_buffer(GTK_TEXT_VIEW(L.txt_prompt)),
        "Photosynthesis is the biological process by which plants convert sunlight into chemical energy. Specifically,", -1);
    L.txt_output = gtk_text_view_new();
    gtk_text_view_set_editable(GTK_TEXT_VIEW(L.txt_output), FALSE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(L.txt_output), GTK_WRAP_WORD);
    gtk_box_pack_start(GTK_BOX(t4), L.txt_prompt, FALSE, FALSE, 4);
    gtk_box_pack_start(GTK_BOX(t4), L.txt_output, TRUE, TRUE, 4);
    gtk_notebook_append_page(GTK_NOTEBOOK(nb), t4, gtk_label_new("4. Playground"));

    refresh_arch_ui();
    refresh_runs_gtk();
    L.ipc = lf_ipc_start(L.python_exe, L.project_root, ipc_cb, NULL);

    gtk_widget_show_all(win);
    gtk_main();
    if (L.ipc) lf_ipc_stop(L.ipc);
    return 0;
}
#endif
