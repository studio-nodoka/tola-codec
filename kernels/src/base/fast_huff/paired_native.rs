include!("paired_body.rs");
#[path = "vector_bank.rs"]
mod bank;
#[path = "fused.rs"]
mod fused;

#[cfg(tola_live)]
#[path = "stereo_packet.rs"]
pub(crate) mod stereo_packet;
