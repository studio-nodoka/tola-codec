// Included inside the dense kernel's live module.
pub fn encode_stream(
    input: impl Read + Send + 'static,
    output: impl Write,
    channels: u8,
    width: u8,
    rate: u32,
    threads: Option<usize>,
) -> IoResult<()> {
    let format = Format {
        channels,
        width,
        rate,
    };
    let workers = packet_pool::worker_count(threads, PACKET_FRAMES, 8);
    packet_encoder::encode(input, output, format, workers, PACKET_FRAMES)
}

pub fn decode_stream(
    mut input: impl Read + Send + 'static,
    output: impl Write,
    expected: Option<(u8, u8, u32)>,
    threads: Option<usize>,
    strict_end: bool,
) -> IoResult<u64> {
    let format = read_header(&mut input)?;
    if expected.is_some_and(|params| params != (format.channels, format.width, format.rate)) {
        return Err("live payload disagrees with TOLA header".into());
    }
    packet_decoder::decode(input, output, format, threads, strict_end)
}

/// Decode complete native packet payloads using reusable encoded and PCM buffers.
pub struct PacketDecoder {
    format: Format,
    pcm: Vec<u8>,
    split_payload: Vec<u8>,
}

impl PacketDecoder {
    pub fn single_worker(
        channels: u8,
        width: u8,
        rate: u32,
        threads: Option<usize>,
    ) -> IoResult<Option<Self>> {
        if packet_pool::worker_count(threads, PACKET_FRAMES, 6) != 1 {
            return Ok(None);
        }
        let format = Format {
            channels,
            width,
            rate,
        };
        format.validate()?;
        Ok(Some(Self {
            format,
            pcm: Vec::new(),
            split_payload: Vec::new(),
        }))
    }

    pub fn read(
        &mut self,
        input: &mut impl std::io::BufRead,
        frames: u32,
        header: &[u8; 9],
    ) -> IoResult<&[u8]> {
        if !(1..=PACKET_FRAMES as u32).contains(&frames) {
            return Err("invalid native live packet length".into());
        }
        let samples = frames as usize;
        let (mode, len, crc) = Frame::parse_block_header(header, samples * self.format.stride())?;
        let buffered = if len == 0 {
            &[][..]
        } else {
            match input.fill_buf() {
                Ok(bytes) => bytes,
                // read_exact below retries interrupted reads on a fragmented packet.
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => &[],
                Err(error) => return Err(error.into()),
            }
        };
        if let Some(payload) = buffered.get(..len) {
            packet_decoder::restore_payload(
                &mut self.pcm,
                self.format,
                samples,
                mode,
                payload,
                crc,
            )?;
            input.consume(len);
        } else {
            self.split_payload.resize(len, 0);
            input.read_exact(&mut self.split_payload)?;
            packet_decoder::restore_payload(
                &mut self.pcm,
                self.format,
                samples,
                mode,
                &self.split_payload,
                crc,
            )?;
        }
        Ok(&self.pcm)
    }
}

/// The stored checksum is PCM CRC XOR position key. Return the key only;
/// callers verify the inferred ordinal before accepting any audio.
pub fn live_position_key(
    channels: u8,
    width: u8,
    rate: u32,
    frames: u32,
    mode: u8,
    payload: &[u8],
    stored_crc: u32,
) -> IoResult<u32> {
    Format {
        channels,
        width,
        rate,
    }
    .validate()?;
    if !(1..=PACKET_FRAMES as u32).contains(&frames) {
        return Err("invalid Live packet length".into());
    }
    let mut header = [0; 9];
    header[0] = mode;
    let (mode, _, _) = Frame::parse_block_header(&header, 0)?;
    let mut pcm = Vec::new();
    packet_decoder::unpack_payload(
        &mut pcm,
        Format {
            channels,
            width,
            rate,
        },
        frames as usize,
        mode,
        payload,
    )?;
    Ok(stored_crc ^ crc32fast::hash(&pcm))
}
