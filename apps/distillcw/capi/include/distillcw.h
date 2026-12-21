/*
 * DistillCW: a CW (Morse) receiver for your own program. MIT license.
 *
 * Link with libdistillcw (.so / .dylib / .dll, or the static libdistillcw.a / distillcw.lib
 * with the platform's system libraries). Build: cargo build --release -p distillcw-capi in
 * apps/distillcw. Guide: docs/en/integration.md.
 *
 * A receiver (dcw_rx) takes audio at any rate, finds the CW stations in it, puts a channel
 * filter and a streaming decoder on each (Skimmer mode) or on one (Single mode), and gives
 * the decoded characters as events. The model is built in (H0b).
 *
 * Threads: a dcw_model may be shared by receivers on any threads. A dcw_rx must be used
 * from one thread at a time. dcw_rx_push runs the model: call it from a worker thread, never
 * from the audio callback.
 *
 * Errors: functions return NULL, 0 or -1 as documented, and dcw_last_error() says why
 * (per thread).
 */
#ifndef DISTILLCW_H
#define DISTILLCW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DcwModel dcw_model;
typedef struct DcwRx dcw_rx;

/* One decoded character, or a word gap (text = " "). */
typedef struct {
    uint64_t channel; /* the channel it was decoded on */
    double freq;      /* the channel's audio frequency, Hz */
    double t;         /* when it was sent: seconds of audio pushed */
    float prob;       /* the decoder's probability, 0-1 (DistillCW answers a call only when
                         every character is 0.7 or more in Skimmer mode, 0.5 in Single) */
    char text[8];     /* UTF-8, NUL-terminated */
} dcw_char;

/* An open channel. */
typedef struct {
    uint64_t id;
    double freq;     /* audio frequency, Hz (follows the station's drift) */
    double level_db; /* carrier level over the last second, dB (relative) */
    double off_s;    /* how long the carrier has been off, s (0.1 s steps); -1: nothing on it */
    int pinned;      /* 1: held (Single mode); 0: closes after 20 s of silence */
} dcw_channel;

const char *dcw_last_error(void);
const char *dcw_version(void);

/* ---- the model ---- */

/* The built-in model. int8 nonzero: int8 (as DistillCW's apps; twice as fast, the same
   copy); 0: float32. NULL on error. */
dcw_model *dcw_model_builtin(int int8);
/* A model from a .dcwt file. NULL on error. */
dcw_model *dcw_model_load(const char *path, int int8);
/* Receivers keep their own reference: the model may be freed before them. */
void dcw_model_free(dcw_model *m);

/* ---- the receiver ---- */

/* Audio at sample_rate Hz (3200-384000), mono float. Starts in Skimmer mode over
   300-1500 Hz with up to 12 channels, our own transmission detected. NULL on error. */
dcw_rx *dcw_rx_new(const dcw_model *m, double sample_rate);
void dcw_rx_free(dcw_rx *rx);

/* The radio's IF filter: width Hz (-6 dB) around pitch Hz. Stations are looked for only
   inside it (a band wider than the filter opens channels on noise). 0 or -1. */
int dcw_rx_set_filter(dcw_rx *rx, double pitch, double width);
/* Skimmer mode: a channel on every station found. 0 or -1. */
int dcw_rx_set_skimmer(dcw_rx *rx);
/* Single mode on the station at freq Hz. Returns the channel's id, 0 on error. */
uint64_t dcw_rx_set_single(dcw_rx *rx, double freq);
/* Single mode on the next station to appear; follow nonzero: move to whoever sends
   elsewhere once the station has been off 1.2 s. 0 or -1. */
int dcw_rx_set_single_auto(dcw_rx *rx, int follow);
/* 1 in Single mode, 0 in Skimmer mode. */
int dcw_rx_is_single(const dcw_rx *rx);

/* Look for our own transmission in the audio (default on: a transceiver's receive audio
   drops while it sends; the gap is filled so the decoders hear on and need no reset).
   Off for an SDR or a remote receiver that hears the band all along. 0 or -1. */
int dcw_rx_set_tx_detect(dcw_rx *rx, int on);
/* Drop characters sent between t0 and t1 (stream time): the time we could not hear, from
   our first element to the break-in delay after our last. 0 or -1. */
int dcw_rx_set_deaf(dcw_rx *rx, double t0, double t1);

/* Feed n samples, any block size. Feed without gaps: push zeros for lost audio, or every
   later time is shifted. 0 or -1. */
int dcw_rx_push(dcw_rx *rx, const float *samples, size_t n);
/* End of a recording: runs the last audio through. 0 or -1. */
int dcw_rx_flush(dcw_rx *rx);
/* Seconds of audio pushed: the clock of every t above. */
double dcw_rx_time(const dcw_rx *rx);

/* Takes up to max decoded characters, oldest first; returns how many. They are final.
   A character comes 0.5-1 s after it was sent, and a word's characters may come up to
   0.8 s apart: take a word as complete at the word gap (" ") or once the carrier is off. */
size_t dcw_rx_poll(dcw_rx *rx, dcw_char *out, size_t max);
/* The open channels (up to max into out); returns how many are open. */
size_t dcw_rx_channels(const dcw_rx *rx, dcw_channel *out, size_t max);

/* The station's keying on channel id: how long his carrier has been off and his unit (a
   dot, 1.2 / wpm s). Once an over of his has been copied (4 characters or more over 1 s or
   more): his unit from that copy and his carrier at 5 ms (his pitch within 25 Hz, his level
   within 6 dB), as DistillCW's S&P operator reads it: returns 2. Before that, from the
   decoder's 15 ms frames, the unit rough (0.6-2 times the true one): returns 1. 0: not known
   (too few elements, or no keying clear of the noise); -1: error. off_s or unit_s may be
   NULL. off_s lags the audio pushed by the channel filter's delay (about 45 ms). A word that
   ends his over (TEST after his call, his call after TEST, TU) is over once
   off_s >= 1.5 * unit_s. */
int dcw_rx_keying(const dcw_rx *rx, uint64_t id, double *off_s, double *unit_s);
/* The peek: what channel id's decoder would still put out if nothing more were sent,
   0.5-1 s before it does (0.12-0.26 s after the station stops). Call it once his carrier
   is off (1.5 units after a word that ends his over); the decoder is not changed, and the
   same characters come later from dcw_rx_poll. Returns how many went into out. */
size_t dcw_rx_peek(const dcw_rx *rx, uint64_t id, dcw_char *out, size_t max);

#ifdef __cplusplus
}
#endif

#endif /* DISTILLCW_H */
