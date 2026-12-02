#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "ipc.h"

struct LFIpcClient {
    pid_t pid;
    int fd_in;
    int fd_out;
    pthread_t reader;
    pthread_mutex_t write_lock;
    volatile int alive;
    LFIpcLineCallback cb;
    void *userdata;
};

static void *reader_thread(void *arg) {
    LFIpcClient *c = (LFIpcClient *)arg;
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    char chunk[4096];
    ssize_t n = 0;
    while ((n = read(c->fd_out, chunk, sizeof(chunk))) > 0) {
        if (len + (size_t)n + 1 > cap) {
            size_t ncap = cap * 2;
            while (ncap < len + (size_t)n + 1) ncap *= 2;
            char *nb = (char *)realloc(buf, ncap);
            if (!nb) break;
            buf = nb; cap = ncap;
        }
        memcpy(buf + len, chunk, (size_t)n);
        len += (size_t)n;
        buf[len] = '\0';

        char *start = buf, *nl = NULL;
        while ((nl = strchr(start, '\n')) != NULL) {
            *nl = '\0';
            if (nl > start && *(nl - 1) == '\r') *(nl - 1) = '\0';
            if (start[0] && c->cb) c->cb(start, c->userdata);
            start = nl + 1;
        }
        size_t rem = len - (size_t)(start - buf);
        if (rem > 0 && start != buf) memmove(buf, start, rem);
        len = rem;
        buf[len] = '\0';
    }
    free(buf);
    c->alive = 0;
    return NULL;
}

LFIpcClient *lf_ipc_start(const char *python_exe, const char *project_root, LFIpcLineCallback cb, void *userdata) {
    int p_in[2], p_out[2];
    if (pipe(p_in) != 0) return NULL;
    if (pipe(p_out) != 0) { close(p_in[0]); close(p_in[1]); return NULL; }

    pid_t pid = fork();
    if (pid < 0) {
        close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]);
        return NULL;
    }
    if (pid == 0) {
        dup2(p_in[0], STDIN_FILENO);
        dup2(p_out[1], STDOUT_FILENO);
        close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]);
        if (project_root && project_root[0]) {
            if (chdir(project_root) != 0) { /* ignore */ }
        }
        execlp(python_exe, python_exe, "-u", "-m", "loopforge.worker", (char *)NULL);
        _exit(127);
    }

    close(p_in[0]);
    close(p_out[1]);

    LFIpcClient *c = (LFIpcClient *)calloc(1, sizeof(LFIpcClient));
    c->pid = pid;
    c->fd_in = p_in[1];
    c->fd_out = p_out[0];
    c->cb = cb;
    c->userdata = userdata;
    c->alive = 1;
    pthread_mutex_init(&c->write_lock, NULL);
    pthread_create(&c->reader, NULL, reader_thread, c);
    return c;
}

int lf_ipc_send(LFIpcClient *c, const char *json_line) {
    if (!c || !c->alive || !json_line) return 0;
    size_t len = strlen(json_line);
    char *buf = (char *)malloc(len + 2);
    if (!buf) return 0;
    memcpy(buf, json_line, len);
    buf[len] = '\n';
    buf[len + 1] = '\0';
    pthread_mutex_lock(&c->write_lock);
    ssize_t w = write(c->fd_in, buf, len + 1);
    pthread_mutex_unlock(&c->write_lock);
    free(buf);
    return (w == (ssize_t)(len + 1)) ? 1 : 0;
}

int lf_ipc_is_alive(LFIpcClient *c) {
    return (c && c->alive) ? 1 : 0;
}

void lf_ipc_stop(LFIpcClient *c) {
    if (!c) return;
    if (c->alive) lf_ipc_send(c, "{\"cmd\":\"quit\"}");
    if (c->fd_in >= 0) { close(c->fd_in); c->fd_in = -1; }
    if (c->pid > 0) {
        struct timespec ts = { 0, 200000000L };
        nanosleep(&ts, NULL);
        int st = 0;
        if (waitpid(c->pid, &st, WNOHANG) == 0) {
            kill(c->pid, SIGTERM);
            waitpid(c->pid, &st, 0);
        }
    }
    if (c->fd_out >= 0) { close(c->fd_out); c->fd_out = -1; }
    pthread_join(c->reader, NULL);
    pthread_mutex_destroy(&c->write_lock);
    free(c);
}
#endif
