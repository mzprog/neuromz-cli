/* device.c — where the program's networks compute: --device auto|cpu|cuda,
 * `set device`, `show device` and the device line of `new` and `train`.
 *
 * The library selects one backend for the whole process (a device is a
 * property of the process: one CUDA context). The program asks for the selected one only when a command
 * is about to compute, so `help`, `load` or `show params` never start a GPU,
 * and an "auto" that finds none falls back to the CPU and says why. */
#include "cli.h"
#include "nmzp.h"

#include <string.h>

static const char *requested(const cli_state *st) { return st->device[0] ? st->device : "auto"; }

int cli_device_set(cli_state *st, const char *name, int by_user) {
    if (!name || (strcmp(name, "auto") && strcmp(name, "cpu") && strcmp(name, "cuda")))
        return cli_fail("--device takes auto, cpu or cuda, got '%s'", name);
    snprintf(st->device, sizeof st->device, "%s", name);
    st->device_set = by_user;
    st->device_ready = 0;
    return 0;
}

int cli_device_apply(cli_state *st) {
    if (st->device_ready) return 0;
    if (nmz_backend_select(requested(st)) != NMZ_OK) {
        fprintf(stderr, "error: --device %s: %s\nhint: --device auto takes the GPU when there is a usable one, else the CPU\n",
                requested(st), nmz_last_error());
        return 1;
    }
    st->device_ready = 1;
    return 0;
}

static double mib(size_t bytes) { return (double)bytes / 1048576.0; }

void cli_device_describe(const cli_state *st, char *value, size_t nv, const char **tag, char *why, size_t nw) {
    nmz_device_info di;
    memset(&di, 0, sizeof di);
    nmz_backend_info(&di);
    snprintf(value, nv, "%s", di.backend);
    *tag = st->device_set ? "[yours]" : "[auto]";
    if (di.mem_total) /* a device */
        snprintf(why, nw, "%s, %.0f MiB%s", di.device, mib(di.mem_total),
                 st->device_set ? "" : ": a usable GPU was found (--device cpu for the CPU)");
    else if (st->device_set)
        snprintf(why, nw, "%s", di.device);
    else /* auto fell back: the library's note says why ("auto: no usable CUDA device (…), using the CPU") */
        snprintf(why, nw, "%s", strncmp(di.note, "auto: ", 6) ? di.note : di.note + 6);
}

void cli_device_memory_report(void) {
    nmz_device_info di;
    memset(&di, 0, sizeof di);
    if (nmz_backend_info(&di) != NMZ_OK || !di.mem_total) return;
    printf("  GPU memory: %.*f MiB at most so far (of %.0f MiB; the library may use %.0f MiB)\n",
           mib(di.mem_peak) < 10 ? 1 : 0, mib(di.mem_peak), mib(di.mem_total), mib(di.mem_limit));
}

static void backend_line(const char *name) {
    nmz_device_info di;
    memset(&di, 0, sizeof di);
    if (nmz_backend_query(name, &di) != NMZ_OK) {
        printf("  %-6s not usable: %s\n", name, di.note);
        return;
    }
    if (di.mem_total)
        printf("  %-6s ready: %s, compute capability %d.%d, %.0f MiB\n", name, di.device, di.cc_major, di.cc_minor,
               mib(di.mem_total));
    else
        printf("  %-6s ready: %s\n", name, di.device);
}

int cli_show_device(cli_state *st) {
    nmz_device_info di;
    char value[16], why[320];
    const char *tag;
    if (cli_device_apply(st)) {
        printf("Device: %s, not usable (above)\n", requested(st));
        cli_json_str("device", requested(st));
        cli_json_bool("ready", 0);
        if (!cli_full()) return 0;
    } else if (!cli_full()) { /* the device and whether it is ready; the rest with --full */
        cli_device_describe(st, value, sizeof value, &tag, why, sizeof why);
        printf("Device: %s, ready (%s%s)\n", value, st->device_set ? "" : "auto: ", why);
        cli_json_str("device", value);
        cli_json_bool("ready", 1);
        cli_json_str("requested", requested(st));
        return 0;
    } else {
        cli_device_describe(st, value, sizeof value, &tag, why, sizeof why);
        printf("Device: %s %s %s\n", value, tag, why);
        cli_json_str("device", value);
        cli_json_bool("ready", 1);
        cli_json_str("requested", requested(st));
        memset(&di, 0, sizeof di);
        nmz_backend_info(&di);
        if (di.mem_total) {
            printf("  compute capability %d.%d; memory %.0f MiB, %.0f MiB free\n", di.cc_major, di.cc_minor,
                   mib(di.mem_total), mib(di.mem_free));
            printf("  held by this program: %.1f MiB now, %.1f MiB at most; it may hold %.0f MiB (NMZ_CUDA_MEMORY)\n",
                   mib(di.mem_used), mib(di.mem_peak), mib(di.mem_limit));
        }
        printf("  requested: %s%s; how it was chosen: %s\n", requested(st), st->device_set ? "" : " (the default)",
               di.note);
    }
    { /* which CPU code runs: the fast kernels or the reference */
        int fast = nmz_cpu_kernels_get() == NMZ_CPU_FAST, t = nmz_threads();
        printf("CPU kernels: %s (%s, %d thread%s)%s\n", fast ? "fast" : "reference",
               fast ? nmz_cpu_fast_isa() : "the reference loops, bit for bit", t, t == 1 ? "" : "s",
               fast ? "; --cpu-kernels reference for the reference loops (trace, step, gradcheck and compare always use them)" : "");
        cli_json_str("cpu_kernels", fast ? "fast" : "reference");
        cli_json_str("cpu_isa", fast ? nmz_cpu_fast_isa() : "reference");
    }
    { /* the GPU driver (native or cuDNN), where there is a GPU */
        nmz_device_info gi;
        memset(&gi, 0, sizeof gi);
        if (nmz_backend_query("cuda", &gi) == NMZ_OK) {
            int dnn = nmz_gpu_driver_get() == NMZ_GPU_CUDNN;
            if (gi.cudnn[0])
                printf("GPU driver: %s (cuDNN %s %s)\n", dnn ? "cudnn" : "native", gi.cudnn,
                       dnn ? "computes the convolutions" : "is installed: --gpu-driver cudnn uses it for the convolutions");
            else
                printf("GPU driver: %s%s (cuDNN: %s)\n", dnn ? "cudnn" : "native",
                       dnn ? ", but cuDNN is not available, so the native code runs" : "", gi.cudnn_reason);
            cli_json_str("gpu_driver", dnn ? "cudnn" : "native");
            cli_json_str("cudnn", gi.cudnn[0] ? gi.cudnn : NULL);
        }
    }
    printf("Devices:\n");
    backend_line("cpu");
    backend_line("cuda");
    /* this program's own versions; with a server, `show device --full` names the protocol both sides speak */
    printf("Program: neuromz-cli %s, protocol %s, library %s\n", NMZ_CLI_VERSION, NMZP_PROTOCOL, NMZ_VERSION_STRING);
    cli_json_str("protocol", NMZP_PROTOCOL);
    if (cli_explain())
        printf("Change it with --device auto|cpu|cuda (for one command, or when starting the shell) or `set device D`.\n"
               "Model files are the same on every device: train on one, load on the other.\n");
    return 0;
}
