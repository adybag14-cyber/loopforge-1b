#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ipc.h"

struct LFIpcClient {
    HANDLE hProc;
    HANDLE hThread;
    HANDLE hStdinWrite;
    HANDLE hStdoutRead;
    HANDLE hReaderThread;
    CRITICAL_SECTION writeLock;
    volatile LONG alive;
    LFIpcLineCallback cb;
    void *userdata;
};

static DWORD WINAPI reader_proc(LPVOID arg) {
    LFIpcClient *c = (LFIpcClient *)arg;
    size_t cap = 65536;
    size_t len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return 0;

    char chunk[4096];
    DWORD nread = 0;
    while (ReadFile(c->hStdoutRead, chunk, sizeof(chunk), &nread, NULL) && nread > 0) {
        if (len + nread + 1 > cap) {
            size_t ncap = cap * 2;
            while (ncap < len + nread + 1) ncap *= 2;
            char *nb = (char *)realloc(buf, ncap);
            if (!nb) break;
            buf = nb;
            cap = ncap;
        }
        memcpy(buf + len, chunk, nread);
        len += nread;
        buf[len] = '\0';

        char *start = buf;
        char *nl = NULL;
        while ((nl = strchr(start, '\n')) != NULL) {
            *nl = '\0';
            if (nl > start && *(nl - 1) == '\r') *(nl - 1) = '\0';
            if (start[0] && c->cb) {
                c->cb(start, c->userdata);
            }
            start = nl + 1;
        }
        size_t rem = len - (size_t)(start - buf);
        if (rem > 0 && start != buf) memmove(buf, start, rem);
        len = rem;
        buf[len] = '\0';
    }

    free(buf);
    InterlockedExchange(&c->alive, 0);
    return 0;
}

LFIpcClient *lf_ipc_start(const char *python_exe, const char *project_root, LFIpcLineCallback cb, void *userdata) {
    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE stdin_r = NULL, stdin_w = NULL;
    HANDLE stdout_r = NULL, stdout_w = NULL;
    if (!CreatePipe(&stdin_r, &stdin_w, &sa, 0)) return NULL;
    if (!CreatePipe(&stdout_r, &stdout_w, &sa, 0)) {
        CloseHandle(stdin_r); CloseHandle(stdin_w);
        return NULL;
    }
    SetHandleInformation(stdin_w, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(stdout_r, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = stdin_r;
    si.hStdOutput = stdout_w;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

    char cmdline[1024];
    snprintf(cmdline, sizeof(cmdline), "\"%s\" -u -m loopforge.worker", python_exe);

    BOOL ok = CreateProcessA(
        NULL,
        cmdline,
        NULL,
        NULL,
        TRUE,
        CREATE_NO_WINDOW,
        NULL,
        project_root,
        &si,
        &pi
    );

    CloseHandle(stdin_r);
    CloseHandle(stdout_w);

    if (!ok) {
        CloseHandle(stdin_w);
        CloseHandle(stdout_r);
        return NULL;
    }

    LFIpcClient *c = (LFIpcClient *)calloc(1, sizeof(LFIpcClient));
    c->hProc = pi.hProcess;
    c->hThread = pi.hThread;
    c->hStdinWrite = stdin_w;
    c->hStdoutRead = stdout_r;
    c->cb = cb;
    c->userdata = userdata;
    c->alive = 1;
    InitializeCriticalSection(&c->writeLock);
    c->hReaderThread = CreateThread(NULL, 0, reader_proc, c, 0, NULL);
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

    DWORD written = 0;
    EnterCriticalSection(&c->writeLock);
    BOOL ok = WriteFile(c->hStdinWrite, buf, (DWORD)(len + 1), &written, NULL);
    LeaveCriticalSection(&c->writeLock);
    free(buf);
    return ok ? 1 : 0;
}

int lf_ipc_is_alive(LFIpcClient *c) {
    return (c && c->alive) ? 1 : 0;
}

void lf_ipc_stop(LFIpcClient *c) {
    if (!c) return;
    if (c->alive) {
        lf_ipc_send(c, "{\"cmd\":\"quit\"}");
    }
    if (c->hStdinWrite) { CloseHandle(c->hStdinWrite); c->hStdinWrite = NULL; }
    if (c->hProc) {
        if (WaitForSingleObject(c->hProc, 1500) == WAIT_TIMEOUT) {
            TerminateProcess(c->hProc, 0);
        }
        CloseHandle(c->hProc);
        c->hProc = NULL;
    }
    if (c->hThread) { CloseHandle(c->hThread); c->hThread = NULL; }
    if (c->hStdoutRead) { CloseHandle(c->hStdoutRead); c->hStdoutRead = NULL; }
    if (c->hReaderThread) {
        WaitForSingleObject(c->hReaderThread, 1000);
        CloseHandle(c->hReaderThread);
        c->hReaderThread = NULL;
    }
    DeleteCriticalSection(&c->writeLock);
    free(c);
}
#endif
