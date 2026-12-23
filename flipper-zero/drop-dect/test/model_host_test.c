/*
 * model_host_test.c — PC-side check of the firmware's model.c (built with
 * MODEL_HOST_TEST, see CMakeLists.txt).
 *
 *   model_host_test <model.json> <TEST.bin> [metrics.json]
 *       Runs model_infer() over every window of a dataset. With metrics.json,
 *       fails unless the result matches the metrics recorded for that run and
 *       the normalization in model.json is the one used.
 *
 *   model_host_test --replay <model.json> <recording.csv>...
 *       Plays raw IMU recordings through the same schedule as monitor.c and
 *       reports which ones would sound the siren.
 */
#include "model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Same values as monitor.c and drop_dect_app.c. */
#define INFER_EVERY_SAMPLES 25
#define DROP_THRESHOLD 0.5f

/* Windows allowed to differ from metrics.json: float rounding can flip a near-tie. */
#define ROUNDING_SLACK 2

static const char* const NAMES[DROP_NUM_CLASSES] = {"idle", "walking", "fidget", "drop"};
static int failures = 0;

static void check(bool ok, const char* what) {
    printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if(!ok) failures++;
}

static void die(const char* what, const char* path) {
    fprintf(stderr, "%s: %s\n", what, path);
    exit(2);
}

static char* read_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if(!f) die("cannot open", path);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    char* buf = malloc((size_t)size + 1);
    if(!buf || fread(buf, 1, (size_t)size, f) != (size_t)size) die("cannot read", path);
    fclose(f);
    buf[size] = '\0';
    return buf;
}

/* First number stored under "key" in a metrics.json. */
static double json_number(const char* json, const char* key) {
    char marker[40];
    snprintf(marker, sizeof(marker), "\"%s\":", key);
    const char* p = strstr(json, marker);
    if(!p) die("metrics.json has no field", key);
    return strtod(p + strlen(marker), NULL);
}

/* ---------------- dataset windows ---------------- */

/* A TRAIN.bin/TEST.bin written by data.py or flip-keeper. */
typedef struct {
    int32_t n, t, f;
    float mean[DROP_N_FEAT], std[DROP_N_FEAT];
    float* x; /* [n][t][f], normalized with the header's mean/std */
    int32_t* y;
} Dataset;

static Dataset load_dataset(const char* path) {
    Dataset d;
    FILE* f = fopen(path, "rb");
    if(!f) die("cannot open", path);
    if(fread(&d.n, 4, 1, f) != 1 || fread(&d.t, 4, 1, f) != 1 || fread(&d.f, 4, 1, f) != 1 ||
       d.n <= 0 || d.t != DROP_N_FEAT_VEC || d.f != DROP_N_FEAT)
        die("not a drop-detector dataset", path);
    size_t nx = (size_t)d.n * DROP_N_FEAT_VEC * DROP_N_FEAT;
    d.x = malloc(nx * sizeof(float));
    d.y = malloc((size_t)d.n * sizeof(int32_t));
    if(!d.x || !d.y || fread(d.mean, 4, DROP_N_FEAT, f) != DROP_N_FEAT ||
       fread(d.std, 4, DROP_N_FEAT, f) != DROP_N_FEAT || fread(d.x, 4, nx, f) != nx ||
       fread(d.y, 4, (size_t)d.n, f) != (size_t)d.n)
        die("short read", path);
    fclose(f);
    return d;
}

/* Rebuilds IMU samples whose features are the ones stored for window `w`, so the
 * firmware does its own feature math and its own normalization. The features only
 * depend on |accel| and |gyro|, so one axis of each is enough. */
static void rebuild_window(const Dataset* d, int w, float ring[DROP_WINDOW][6]) {
    const float* x = &d->x[(size_t)w * DROP_N_FEAT_VEC * DROP_N_FEAT];
    double raw[DROP_N_FEAT];
    memset(ring, 0, sizeof(float) * DROP_WINDOW * 6);
    for(int t = 0; t < DROP_N_FEAT_VEC; t++) {
        for(int f = 0; f < DROP_N_FEAT; f++)
            raw[f] = (double)x[t * DROP_N_FEAT + f] * d->std[f] + d->mean[f];
        ring[t + 1][0] = (float)sqrt(fmax(raw[0], 0.0));
        ring[t + 1][3] = (float)sqrt(fmax(raw[1], 0.0));
        if(t == 0) { /* the sample before the first feature vector */
            ring[0][0] = (float)sqrt(fmax(raw[0] - raw[2], 0.0));
            ring[0][3] = (float)sqrt(fmax(raw[1] - raw[3], 0.0));
        }
    }
}

static void check_dataset(const DropModel* model, const char* bin_path, const char* metrics_path) {
    static float ring[DROP_WINDOW][6];
    Dataset d = load_dataset(bin_path);
    int right[DROP_NUM_CLASSES] = {0}, total[DROP_NUM_CLASSES] = {0}, correct = 0;
    for(int w = 0; w < d.n; w++) {
        rebuild_window(&d, w, ring);
        int cls = model_infer(model, (const float(*)[6])ring, 0, NULL);
        total[d.y[w]]++;
        if(cls == d.y[w]) {
            right[d.y[w]]++;
            correct++;
        }
    }
    printf("%s\n  accuracy %d/%d = %.2f%%\n", bin_path, correct, d.n, 100.0 * correct / d.n);
    for(int c = 0; c < DROP_NUM_CLASSES; c++) {
        if(total[c])
            printf("  %-8s recall %d/%d = %.1f%%\n", NAMES[c], right[c], total[c], 100.0 * right[c] / total[c]);
        else
            printf("  %-8s no windows in this set\n", NAMES[c]);
    }

    if(metrics_path) {
        char* metrics = read_file(metrics_path);
        check(d.n == (int)json_number(metrics, "test_total"), "dataset is the one the run was scored on");
        check(abs(correct - (int)json_number(metrics, "test_correct")) <= ROUNDING_SLACK,
              "accuracy matches metrics.json");
        check(total[DROP_CLASS_DROP] > 0 &&
                  fabs((double)right[DROP_CLASS_DROP] / total[DROP_CLASS_DROP] - json_number(metrics, "drop")) < 1e-3,
              "drop recall matches metrics.json");
        free(metrics);
    }
    free(d.x);
    free(d.y);
}

/* ---------------- normalization in model.json ---------------- */

/* Copy of `json` with its "normalization" block hidden and `block` put in its place. */
static char* with_normalization(const char* json, const char* block) {
    size_t len = strlen(json) + strlen(block) + 1;
    char* out = malloc(len);
    const char* brace = strchr(json, '{');
    if(!out || !brace) die("cannot edit", "model.json");
    snprintf(out, len, "{%s%s", block, brace + 1);
    char* old = strstr(out + 1 + strlen(block), "\"normalization\"");
    if(old) old[1] = 'x';
    return out;
}

static bool parse_with(DropModel* model, const char* json, const char* block) {
    char* edited = with_normalization(json, block);
    bool ok = model_parse(model, edited);
    free(edited);
    return ok;
}

static void check_normalization(const DropModel* shipped, const char* json, const char* bin_path) {
    static float ring[DROP_WINDOW][6];
    static DropModel other;
    float want[DROP_NUM_CLASSES], got[DROP_NUM_CLASSES];
    Dataset d = load_dataset(bin_path);
    rebuild_window(&d, 0, ring);
    model_infer(shipped, (const float(*)[6])ring, 0, want);

    check(strstr(json, "\"normalization\"") != NULL, "model.json carries its normalization");
    check(parse_with(&other, json, ""), "model.json without normalization still loads");
    model_infer(&other, (const float(*)[6])ring, 0, got);
    check(memcmp(want, got, sizeof(got)) == 0, "constants in model.c match model.json");

    check(parse_with(&other, json, "\"normalization\": {\"mean\": [0, 0, 0, 0], \"std\": [1, 1, 1, 1]},"),
          "other normalization loads");
    model_infer(&other, (const float(*)[6])ring, 0, got);
    check(memcmp(want, got, sizeof(got)) != 0, "normalization is read from model.json");

    check(!parse_with(&other, json, "\"normalization\": {\"mean\": [0, 0, 0, 0], \"std\": [1, 0, 1, 1]},"),
          "zero std is rejected");
    check(!parse_with(&other, json, "\"normalization\": {\"mean\": [0, 0, 0], \"std\": [1, 1, 1, 1]},"),
          "incomplete normalization is rejected");
    free(d.x);
    free(d.y);
}

/* ---------------- recordings ---------------- */

/* True if the recording would sound the siren. Mirrors the loop in monitor.c. */
static bool replay(const DropModel* model, const char* csv_path) {
    static float ring[DROP_WINDOW][6];
    char line[256];
    FILE* f = fopen(csv_path, "r");
    if(!f) die("cannot open", csv_path);
    int head = 0, count = 0, since_infer = 0;
    bool siren = false;
    while(!siren && fgets(line, sizeof(line), f)) {
        float s[6];
        if(sscanf(line, "%*[^,],%f,%f,%f,%f,%f,%f", &s[0], &s[1], &s[2], &s[3], &s[4], &s[5]) != 6)
            continue; /* header */
        int widx = (head + count) % DROP_WINDOW;
        if(count < DROP_WINDOW)
            count++;
        else
            head = (head + 1) % DROP_WINDOW;
        memcpy(ring[widx], s, sizeof(s));
        since_infer++;
        if(count >= DROP_WINDOW && since_infer >= INFER_EVERY_SAMPLES) {
            float probs[DROP_NUM_CLASSES];
            since_infer = 0;
            siren = model_infer(model, (const float(*)[6])ring, head, probs) == DROP_CLASS_DROP &&
                    probs[DROP_CLASS_DROP] >= DROP_THRESHOLD;
        }
    }
    fclose(f);
    return siren;
}

int main(int argc, char** argv) {
    bool replay_mode = argc > 1 && strcmp(argv[1], "--replay") == 0;
    if(replay_mode ? argc < 4 : (argc != 3 && argc != 4)) {
        fprintf(stderr,
                "usage: %s <model.json> <TEST.bin> [metrics.json]\n"
                "       %s --replay <model.json> <recording.csv>...\n", argv[0], argv[0]);
        return 2;
    }
    const char* model_path = argv[replay_mode ? 2 : 1];
    char* json = read_file(model_path);
    static DropModel model;
    if(!model_parse(&model, json)) die("model_parse rejected", model_path);

    if(replay_mode) {
        int sirens = 0;
        for(int i = 3; i < argc; i++) {
            bool siren = replay(&model, argv[i]);
            printf("%-6s %s\n", siren ? "SIREN" : "quiet", argv[i]);
            sirens += siren;
        }
        printf("%d of %d recordings sounded the siren\n", sirens, argc - 3);
    } else {
        check_dataset(&model, argv[2], argc == 4 ? argv[3] : NULL);
        if(argc == 4) check_normalization(&model, json, argv[2]);
    }
    free(json);
    if(failures) printf("%d check(s) failed\n", failures);
    return failures ? 1 : 0;
}
