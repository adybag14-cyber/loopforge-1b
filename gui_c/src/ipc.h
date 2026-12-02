#ifndef LOOPFORGE_IPC_H
#define LOOPFORGE_IPC_H

/* Callback invoked on background reader thread whenever one NDJSON line arrives from python worker. */
typedef void (*LFIpcLineCallback)(const char *json_line, void *userdata);

typedef struct LFIpcClient LFIpcClient;

/* Spawn `python -u -m loopforge.worker` over anonymous OS pipes (ZERO TCP ports!). */
LFIpcClient *lf_ipc_start(const char *python_exe, const char *project_root, LFIpcLineCallback cb, void *userdata);

/* Send one NDJSON command line over stdin pipe (newline appended automatically). Returns 1 on success. */
int lf_ipc_send(LFIpcClient *c, const char *json_line);

/* Returns 1 if worker child process is alive. */
int lf_ipc_is_alive(LFIpcClient *c);

/* Gracefully quit and close pipes/handles. */
void lf_ipc_stop(LFIpcClient *c);

#endif /* LOOPFORGE_IPC_H */
