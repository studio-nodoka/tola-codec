use std::{fs, io::Cursor};
use tola::{AnyResult, ArchiveOptions, Compression, PcmReader, Recording, Sample, SurroundMode};

// Produced by studio-nodoka/tola 863e78e with encode and encode-live, 48 kHz,
// mask 0x3f. Each 18-byte frame contains six distinct little-endian samples.
// Reverse the bytes at stripe boundaries to catch off-by-one seeks.
const FILE: &[u8] = include_bytes!("fixtures/legacy-51.tola");
const LIVE: &[u8] = include_bytes!("fixtures/legacy-live-51.tola");

fn frames(count: usize, reversed: bool) -> Vec<u8> {
    let mut frame = (1u8..=18).collect::<Vec<_>>();
    if reversed {
        frame.reverse();
    }
    frame.repeat(count)
}

#[test]
fn legacy_file_seeks_across_groups_and_survives_a_header_rewrite() -> AnyResult<()> {
    let mut reader = PcmReader::from_reader(Cursor::new(FILE))?;
    assert_eq!(reader.compression(), Compression::Other);
    assert_eq!(reader.native_chunk_frames(0), None);
    assert_eq!(reader.frames(), 131_075);
    assert_eq!(reader.channel_mask(), 0x3f);
    let mut slice = Vec::new();
    reader.read_range(131_071, 3, &mut slice)?;
    assert_eq!(slice, [frames(1, false), frames(2, true)].concat());

    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.tola");
    let sealed = dir.path().join("sealed.tola");
    fs::write(&input, FILE)?;
    tola::seal(&input, &sealed)?;
    assert_eq!(&fs::read(&sealed)?[28..32], &[1, 0, 24, 0]);
    let mut recording = Recording::open(&sealed)?;
    recording.quick_verify()?;
    let mut pcm = Vec::new();
    recording.decode_to(&mut pcm)?;
    assert_eq!(pcm, [frames(131_072, false), frames(3, true)].concat());
    Ok(())
}

#[test]
fn legacy_live_keeps_the_short_first_stripe() -> AnyResult<()> {
    let mut pcm = Vec::new();
    let count = tola::decode_live(LIVE, &mut pcm, |format| {
        assert_eq!(format.audio.channels, 6);
        assert_eq!(format.audio.rate, 48_000);
        assert_eq!(format.sample, Sample::Integer(24));
        assert_eq!(format.mask, 0x3f);
        Ok(())
    })?;
    assert_eq!(count, 6155);
    assert_eq!(
        pcm,
        [frames(4096, false), frames(2048, true), frames(11, false)].concat()
    );
    Ok(())
}

#[test]
fn default_and_legacy_output_have_distinct_descriptors_and_identical_audio() -> AnyResult<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.tola");
    let wav = dir.path().join("source.wav");
    fs::write(&input, FILE)?;
    tola::restore(input, &wav)?;
    let opts = ArchiveOptions {
        verify: true,
        ..Default::default()
    };
    let modern = dir.path().join("modern.tola");
    let legacy = dir.path().join("legacy.tola");
    tola::archive(&wav, &modern, &opts)?;
    tola::archive_tagged_with_surround(&wav, &legacy, &opts, &[], None, SurroundMode::Legacy)?;
    for (path, descriptor, compression) in [
        (modern, 5, Compression::AdaptiveMultichannel),
        (legacy, 1, Compression::Other),
    ] {
        assert_eq!(&fs::read(&path)?[28..32], &[descriptor, 0, 24, 0]);
        let mut recording = Recording::open(path)?;
        assert_eq!(recording.compression(), compression);
        let mut slice = Vec::new();
        recording.read_range(131_072, 3, &mut slice)?;
        assert_eq!(slice, frames(3, true));
    }
    Ok(())
}

#[test]
fn adaptive_descriptor_still_requires_supported_pcm() {
    for (channels, width, bits) in [(2, 3, 24), (17, 3, 24), (6, 4, 24), (6, 3, 20)] {
        let mut bytes = FILE.to_vec();
        bytes[6] = channels;
        bytes[7] = width;
        bytes[12..16].fill(0);
        bytes[28..32].copy_from_slice(&[5, 0, bits, 0]);
        let crc = crc32fast::hash(&bytes[..32]);
        bytes[32..36].copy_from_slice(&crc.to_le_bytes());
        let err = PcmReader::from_reader(Cursor::new(bytes)).err().unwrap();
        assert!(
            err.to_string()
                .contains("inconsistent Adaptive Multichannel")
        );
    }
}
