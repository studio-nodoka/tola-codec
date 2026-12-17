include!("paired_body.rs");
#[path = "portable_bank.rs"]
mod bank;
#[path = "portable_fused.rs"]
mod fused;

#[cfg(tola_live)]
#[path = "stereo_packet.rs"]
pub(crate) mod stereo_packet;
