//! 3GPP TR 38.901 channel models.
//!
//! - **TDL** — Tapped Delay Line models (A-E) for generic outdoor scenarios.
//! - **CDL** — Cluster Delay Line models (A-E) for MIMO channel modeling.

pub mod cdl;
pub mod tdl;

pub use cdl::{CDL, CDLModel};
pub use tdl::{TDL, TDLModel};
