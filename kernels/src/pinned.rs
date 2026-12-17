//! The kernel ID is fixed at build time. Configuration is independent of call order.
#[cfg(not(tola_archive))]
pub const MAGIC: [u8; 4] = *b"VS64";
#[cfg(tola_archive)]
pub const MAGIC: [u8; 4] = *b"GLDP";
