/*
 * Decode every CW station in a WAV file (16-bit PCM, mono or stereo: the first channel)
 * through the C API, as a logger would: audio in blocks, characters polled, the peek once a
 * station's carrier is off.
 *
 *   cd apps/distillcw && cargo build --release -p distillcw-capi
 *   cc -O2 -Icapi/include capi/examples/decode_wav.c -Ltarget/release -ldistillcw -o decode_wav
 *   ./decode_wav recording.wav          (Linux: LD_LIBRARY_PATH=target/release ./decode_wav ...)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "distillcw.h"

static uint32_t u32le(const unsigned char *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t u16le(const unsigned char *p) { return (uint16_t)(p[0] | p[1] << 8); }

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s recording.wav\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    unsigned char h[12], ck[8];
    if (fread(h, 1, 12, f) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4)) {
        fprintf(stderr, "not a WAV file\n");
        return 1;
    }
    unsigned rate = 0, chans = 0, bits = 0;
    uint32_t data_len = 0;
    while (fread(ck, 1, 8, f) == 8) { /* find "fmt " and "data" */
        uint32_t len = u32le(ck + 4);
        if (!memcmp(ck, "fmt ", 4)) {
            unsigned char fmt[16];
            if (len < 16 || fread(fmt, 1, 16, f) != 16) return 1;
            chans = u16le(fmt + 2); rate = u32le(fmt + 4); bits = u16le(fmt + 14);
            fseek(f, len - 16 + (len & 1), SEEK_CUR);
        } else if (!memcmp(ck, "data", 4)) {
            data_len = len;
            break;
        } else {
            fseek(f, len + (len & 1), SEEK_CUR);
        }
    }
    if (bits != 16 || !chans || !rate || !data_len) {
        fprintf(stderr, "need 16-bit PCM\n");
        return 1;
    }

    dcw_model *m = dcw_model_builtin(1); /* int8 */
    dcw_rx *rx = m ? dcw_rx_new(m, rate) : NULL;
    if (!rx) { fprintf(stderr, "%s\n", dcw_last_error()); return 1; }
    dcw_model_free(m);          /* the receiver keeps its own reference */
    dcw_rx_set_tx_detect(rx, 0); /* a recording: never muted by our own transmission */

    size_t block = rate / 10;    /* 0.1 s */
    int16_t *pcm = malloc(block * chans * sizeof *pcm);
    float *x = malloc(block * sizeof *x);
    dcw_char ev[256];
    dcw_channel chs[64];
    uint64_t peeked[64] = {0};
    uint32_t left = data_len / (2 * chans);
    while (left > 0) {
        size_t n = fread(pcm, 2 * chans, left < block ? left : block, f);
        if (n == 0) break;
        left -= (uint32_t)n;
        for (size_t i = 0; i < n; i++) x[i] = pcm[i * chans] / 32768.0f;
        if (dcw_rx_push(rx, x, n) < 0) { fprintf(stderr, "%s\n", dcw_last_error()); return 1; }

        size_t k;
        while ((k = dcw_rx_poll(rx, ev, 256)) > 0)
            for (size_t i = 0; i < k; i++)
                printf("%8.2f s  ch %2llu  %6.1f Hz  %s  p=%.2f\n", ev[i].t,
                       (unsigned long long)ev[i].channel, ev[i].freq,
                       ev[i].text[0] == ' ' ? "_" : ev[i].text, ev[i].prob);

        /* once a station has been off 2 of his units (a rough unit: see distillcw.h), show
           what the peek already has */
        size_t nch = dcw_rx_channels(rx, chs, 64);
        for (size_t c = 0; c < nch && c < 64; c++) {
            double off, unit;
            if (dcw_rx_keying(rx, chs[c].id, &off, &unit) == 1 && off >= 2 * unit && off < 1.0) {
                if (peeked[c] == chs[c].id) continue; /* once per pause */
                peeked[c] = chs[c].id;
                size_t p = dcw_rx_peek(rx, chs[c].id, ev, 256);
                if (p > 0) {
                    printf("%8.2f s  ch %2llu  peek (off %.2f s):", dcw_rx_time(rx),
                           (unsigned long long)chs[c].id, off);
                    for (size_t i = 0; i < p; i++) printf(" %s", ev[i].text[0] == ' ' ? "_" : ev[i].text);
                    printf("\n");
                }
            } else {
                peeked[c] = 0;
            }
        }
    }
    dcw_rx_flush(rx);
    size_t k;
    while ((k = dcw_rx_poll(rx, ev, 256)) > 0)
        for (size_t i = 0; i < k; i++)
            printf("%8.2f s  ch %2llu  %6.1f Hz  %s  p=%.2f\n", ev[i].t, (unsigned long long)ev[i].channel,
                   ev[i].freq, ev[i].text[0] == ' ' ? "_" : ev[i].text, ev[i].prob);
    dcw_rx_free(rx);
    free(pcm);
    free(x);
    fclose(f);
    return 0;
}
