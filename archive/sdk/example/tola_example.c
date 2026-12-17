#include <stdio.h>
#include "tola.h"

static int32_t write_pcm(void *output, const uint8_t *pcm, size_t bytes)
{
    return fwrite(pcm, 1, bytes, (FILE *)output) == bytes ? 0 : -1;
}

int main(int argc, char **argv)
{
    if (tola_abi_version() != TOLA_ABI_VERSION) {
        fprintf(stderr, "Incompatible TOLA ABI\n");
        return 1;
    }
    if (argc == 4) {
        if (tola_encode_file(argv[1], argv[2], TOLA_FAST | TOLA_VERIFY, 0) != 0 ||
            tola_restore_file(argv[2], argv[3], 0) != 0) {
            fprintf(stderr, "%s\n", tola_last_error());
            return 1;
        }
        return 0;
    }
    if (argc != 3) {
        fprintf(stderr, "Usage: tola_example recording.tola output.pcm\n       tola_example source.wav output.tola restored.wav\n");
        return 1;
    }
    TolaRecording *recording = tola_open_utf8(argv[1]);
    TolaInfo info;
    if (!recording || tola_get_info(recording, &info) != 0) {
        fprintf(stderr, "%s\n", tola_last_error());
        tola_close(recording);
        return 1;
    }
    if (info.packed_dsd) {
        fprintf(stderr, "This example requires PCM input\n");
        tola_close(recording);
        return 1;
    }
    FILE *output = fopen(argv[2], "wbx");
    if (!output) {
        perror(argv[2]);
        tola_close(recording);
        return 1;
    }
    /* Extract up to one second beginning at the middle frame. */
    uint64_t first = info.frames / 2;
    uint64_t remaining = info.frames - first;
    uint64_t count = remaining < info.rate ? remaining : info.rate;
    int failed = tola_read_range(recording, first, count, write_pcm, output) != 0;
    if (failed)
        fprintf(stderr, "%s\n", tola_last_error());
    if (fclose(output) != 0) {
        perror(argv[2]);
        failed = 1;
    }
    tola_close(recording);
    return failed;
}
